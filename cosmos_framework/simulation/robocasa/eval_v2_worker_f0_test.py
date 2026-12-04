"""The actual inherited-socket Worker and V5 lifecycle with a CPU-only environment."""

import hashlib
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from cosmos_framework.evaluation.robocasa_v2 import store, wire
from cosmos_framework.simulation.robocasa import egl_lifecycle, eval_v2_worker, render_devices


class CpuEnvironment:
    def __init__(self):
        self.calls = []
        self.initial_success = False
        self.close_error = None

    def reset(self):
        self.calls.append(("reset", threading.get_ident()))
        return {"fixture_frame": len(self.calls)}

    def _check_success(self):
        return self.initial_success

    def close(self):
        self.calls.append(("close", threading.get_ident()))
        if self.close_error is not None:
            raise self.close_error


class RetainedW1:
    """CPU stand-in for W1's retained reset sample, with no observation API."""

    def __init__(self, env, *, environment_id, canonicalize, reset):
        self.env = env
        self.reset = reset
        self.backend = SimpleNamespace(reset_observation=None)

    def sample_reset(self, reset_index):
        self.backend.reset_observation = self.reset()
        return self.backend.reset_observation

    def disconnect(self):
        self.env.close()


@pytest.fixture
def native_slot(tmp_path, monkeypatch):
    for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    w1 = ModuleType("environment.robocasa")
    w1.RoboCasaEnvironment = RetainedW1
    monkeypatch.setitem(sys.modules, "environment.robocasa", w1)

    metadata = tmp_path / "dataset/extras/dataset_meta.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(b"{}\n")
    task_root = tmp_path / "tasks"
    cfg = {
        "task_root": str(task_root),
        "nonce": "fixture-nonce",
        "physical_slot_id": "fixture-slot",
        "manifest_digest": "fixture-manifest",
        "coordinator_lease_id": "fixture-lease",
        "episodes_per_task": 1,
        "runtime_args": {"expected_runtime_digest": "CPU_TEST_FACTORY"},
        "settings": {"environment_runtime": True},
        "rendering": {"backend": "osmesa", "render_gpu_id": None, "expected_device": None},
        "tasks": {
            "CloseFridge": {
                "dataset_dir": str(metadata.parent.parent),
                "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
                "horizon": 900,
            }
        },
    }
    attempt = {
        "task": "CloseFridge",
        "attempt_id": "a" * 32,
        "stream_id": "b" * 32,
        "physical_slot_id": cfg["physical_slot_id"],
        "worker_id": "c" * 32,
        "seed": 0,
        "lease_id": cfg["coordinator_lease_id"],
        "manifest_digest": cfg["manifest_digest"],
        "episode": 0,
        "generation": 0,
    }
    grant = {
        "task": attempt["task"],
        "environment_id": "d" * 32,
        "physical_slot_id": cfg["physical_slot_id"],
        "manifest_digest": cfg["manifest_digest"],
        "seed": 0,
    }
    scope = task_root / attempt["task"]
    store.save(scope / "slots/ep_000/attempts/000000.json", attempt)
    store.save(
        scope / "streams" / f"{attempt['stream_id']}.json",
        {
            key: attempt[key]
            for key in (
                "worker_id",
                "seed",
                "lease_id",
                "manifest_digest",
            )
        },
    )
    store.save(scope / "environments" / f"{grant['environment_id']}.json", grant)
    env = CpuEnvironment()

    def factory(task, spec, committed_grant):
        assert task == attempt["task"] and committed_grant == grant
        env.calls.append(("construct", threading.get_ident()))
        return env

    return SimpleNamespace(cfg=cfg, attempt=attempt, grant=grant, env=env, factory=factory)


@contextmanager
def worker(slot):
    client, native = socket.socketpair()
    with client, native, ThreadPoolExecutor(max_workers=1) as thread:
        client.settimeout(4)
        done = thread.submit(eval_v2_worker.serve, native, slot.cfg, factory=slot.factory)
        try:
            ready = wire.receive(client)
            assert ready["kind"] == "READY" and ready["state"] == "IDLE"
            yield SimpleNamespace(channel=client, ready=ready, done=done)
        finally:
            with suppress(OSError):
                client.shutdown(socket.SHUT_RDWR)


def request(slot, wire_actor, op, request_id, **payload):
    wire.send(wire_actor.channel, {"op": op, "request_id": request_id, "nonce": slot.cfg["nonce"], **payload})
    reply = wire.receive(wire_actor.channel)
    assert reply.get("request_id") == request_id
    return reply


def check_stock_receipt(slot, ready, result):
    proof = result["egl_lifecycle"]
    expected = egl_lifecycle.expected_binding(slot.cfg, ready["pid"])
    egl_lifecycle.validate_receipt(proof, expected, "close", ready["egl_lifecycle"])
    path = Path(slot.cfg["task_root"]).parent / "egl_lifecycle_workers/fixture-nonce_close.json"
    assert store.read(path) == proof
    return proof


def test_stock_worker_progression_has_no_private_f0_fence(native_slot):
    slot = native_slot
    slot.env.initial_success = True
    with worker(slot) as actor:
        assert "private_f0" not in actor.ready
        start = request(slot, actor, "start_episode", "start", attempt=slot.attempt, grant=slot.grant)
        assert start["state"] == "ENV_READY"
        first = request(slot, actor, "initialize", "init-0")
        second = request(slot, actor, "initialize", "init-1")
        assert [reply["sampling"]["environment_reset_index"] for reply in (first, second)] == [0, 1]
        assert request(slot, actor, "finish_without_session", "finish")["state"] == "CLEAN"
        closed = request(slot, actor, "close", "close")
        assert closed["closed"] is True and closed["clean"] is True
        check_stock_receipt(slot, actor.ready, closed)
        assert actor.done.result(4) is None
    assert [call for call, _ in slot.env.calls] == ["construct", "reset", "reset", "close"]


def test_private_release_rejection_precedes_renderer(native_slot, monkeypatch):
    fixture = native_slot
    fixture.cfg["private_f0"] = {}
    parent = ModuleType("environment")
    private = ModuleType("environment.f0_private")
    monkeypatch.setitem(sys.modules, "environment", parent)
    monkeypatch.setattr(parent, "f0_private", private, raising=False)

    def deny(cfg, *, test_factory):
        assert test_factory and cfg is fixture.cfg
        assert cfg["rendering"]["backend"] == "osmesa"
        raise ValueError("fixture unconsumed F0 release")

    def unexpected_rendering(*args, **kwargs):
        pytest.fail("a rejected private launch touched rendering")

    private.verify_private_launch = deny
    monkeypatch.setattr(render_devices, "configure", unexpected_rendering)
    client, native = socket.socketpair()
    with client, native:
        with pytest.raises(ValueError, match="fixture unconsumed F0 release"):
            eval_v2_worker.serve(native, fixture.cfg, factory=fixture.factory)
        assert wire.receive(client)["kind"] == "FATAL"
    assert fixture.env.calls == []
