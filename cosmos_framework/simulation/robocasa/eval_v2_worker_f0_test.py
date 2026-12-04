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
from cosmos_framework.simulation.robocasa import egl_lifecycle, eval_v2_slot, eval_v2_worker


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
def worker(slot, **options):
    client, native = socket.socketpair()
    with client, native, ThreadPoolExecutor(max_workers=1) as thread:
        client.settimeout(4)
        done = thread.submit(eval_v2_worker.serve, native, slot.cfg, factory=slot.factory, **options)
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


class F0BindingFixture:
    """CPU substitute for the private Root admission and Reader callbacks."""

    def __init__(self, fixture):
        self.fixture = fixture
        self.requests = []
        self.initialized = None
        self.closed = None
        self.sample = None
        self.native_return = None
        self.before_reply = None

    def bind(self, *, slot, startup_receipt):
        assert slot.state == "IDLE"
        assert threading.get_ident() == startup_receipt["owner_thread"]
        self.slot, self.startup = slot, startup_receipt
        return self

    def before_dispatch(self, message, *, request_sha256):
        assert threading.get_ident() == self.startup["owner_thread"]
        assert message["nonce"] == self.startup["nonce"]
        assert request_sha256 == store.digest(message)
        if message["op"] == "start_episode" and (
            message["attempt"] != self.fixture.attempt
            or message.get("grant") != self.fixture.grant
            or message.get("health_only", False) is not False
        ):
            raise ValueError("fixture F0 scope rejected")
        self.requests.append((message["request_id"], request_sha256))

    def initialize_return(self, message, result, *, request_sha256, native_response_sha256):
        assert threading.get_ident() == self.startup["owner_thread"]
        if self.native_return is not None:
            assert result is self.native_return[0]
        assert self.slot.reset_index == 0
        self.sample = self.slot.engine.environment.backend.reset_observation
        assert self.sample is self.slot.engine.observation
        assert native_response_sha256 == store.digest(result)
        self.initialized = self.proof(message, request_sha256, native_response_sha256)
        if self.before_reply is not None:
            self.before_reply()
        return self.initialized

    def cleanup_return(self, message, result, *, request_sha256, native_response_sha256):
        assert threading.get_ident() == self.startup["owner_thread"]
        assert native_response_sha256 == store.digest(result)
        assert result["egl_lifecycle"]["owner_thread"] == self.startup["owner_thread"]
        self.closed = {
            **self.proof(message, request_sha256, native_response_sha256),
            "initialize_sha256": store.digest(self.initialized) if self.initialized is not None else None,
        }
        return self.closed

    @staticmethod
    def proof(message, request_sha256, native_response_sha256):
        return {
            "request_id": message["request_id"],
            "nonce": message["nonce"],
            "request_sha256": request_sha256,
            "native_response_sha256": native_response_sha256,
        }


START, INITIALIZE, CLOSE, REPLAY = (char * 32 for char in "1234")


def start_f0(slot, actor):
    return request(slot, actor, "start_episode", START, attempt=slot.attempt, grant=slot.grant)


def test_private_worker_binds_same_initialize_and_v5_receipts(native_slot, monkeypatch):
    slot = native_slot
    f0 = F0BindingFixture(slot)
    native_values = []
    initialize = eval_v2_slot.SimSlot.initialize

    def remember_original(instance):
        result = initialize(instance)
        native_values.append(result)
        return result

    monkeypatch.setattr(eval_v2_slot.SimSlot, "initialize", remember_original)
    f0.native_return = native_values
    with worker(slot, private_f0=f0.bind) as actor:
        assert start_f0(slot, actor)["state"] == "ENV_READY"
        response = request(slot, actor, "initialize", INITIALIZE)
        assert response["initial_success"] is False and response["sampling"]["environment_reset_index"] == 0
        assert response["private_f0"] == f0.initialized
        assert "private_f0" not in native_values[0] and "request_id" not in native_values[0]
        assert f0.initialized["native_response_sha256"] == store.digest(native_values[0])
        closed = request(slot, actor, "close", CLOSE)
        assert closed["closed"] is True and closed["clean"] is False
        proof = check_stock_receipt(slot, actor.ready, closed)
        assert closed["private_f0"] == f0.closed
        assert f0.closed["initialize_sha256"] == store.digest(f0.initialized)
        assert f0.closed["native_response_sha256"] == store.digest(
            {"closed": True, "clean": False, "egl_lifecycle": proof}
        )
        assert [rid for rid, _ in f0.requests] == [START, INITIALIZE, CLOSE]
        assert actor.done.result(4) is None
    assert [call for call, _ in slot.env.calls] == ["construct", "reset", "close"]
    assert len({owner for _, owner in slot.env.calls}) == 1


@pytest.mark.parametrize("after_start", [False, True])
def test_private_close_before_initialize_keeps_only_the_native_retirement_proof(native_slot, after_start):
    slot = native_slot
    f0 = F0BindingFixture(slot)
    with worker(slot, private_f0=f0.bind) as actor:
        if after_start:
            start_f0(slot, actor)
        closed = request(slot, actor, "close", CLOSE)
        assert closed["closed"] is True and closed["clean"] is not after_start
        proof = check_stock_receipt(slot, actor.ready, closed)
        assert closed["private_f0"]["initialize_sha256"] is None
        assert f0.closed["native_response_sha256"] == store.digest(
            {"closed": True, "clean": not after_start, "egl_lifecycle": proof}
        )
        assert actor.done.result(4) is None
    assert f0.initialized is None and f0.sample is None
    assert [call for call, _ in slot.env.calls] == (["construct", "close"] if after_start else [])


@pytest.mark.parametrize(
    ("progress", "op", "request_id", "foreign", "dispatched"),
    [
        (0, "initialize", INITIALIZE, None, []),
        (0, "execute", INITIALIZE, None, []),
        (0, "observe", INITIALIZE, None, []),
        (0, "start_episode", START, "nonce", []),
        (0, "start_episode", START, "grant", []),
        (1, "start_episode", REPLAY, None, ["construct", "close"]),
        (1, "initialize", START, None, ["construct", "close"]),
        (2, "initialize", REPLAY, None, ["construct", "reset", "close"]),
        (2, "finish_without_session", REPLAY, None, ["construct", "reset", "close"]),
    ],
)
def test_private_receive_denies_before_stock_dispatch(native_slot, progress, op, request_id, foreign, dispatched):
    slot = native_slot
    f0 = F0BindingFixture(slot)
    with worker(slot, private_f0=f0.bind) as actor:
        if progress >= 1:
            start_f0(slot, actor)
        if progress == 2:
            request(slot, actor, "initialize", INITIALIZE)
        message = {"op": op, "request_id": request_id, "nonce": slot.cfg["nonce"]}
        if op == "start_episode":
            message.update(attempt=slot.attempt, grant=slot.grant)
        if foreign == "nonce":
            message["nonce"] = "foreign-nonce"
        elif foreign == "grant":
            message["grant"] = dict(slot.grant, seed=23)
        wire.send(actor.channel, message)
        assert wire.receive(actor.channel)["kind"] == "FATAL"
        with pytest.raises(ValueError):
            actor.done.result(4)
    assert [call for call, _ in slot.env.calls] == dispatched
    assert f0.closed is None  # Fallback cleanup is never a scoped Close ACK.


def test_lost_initialize_reply_keeps_the_captured_cut_and_never_retries(native_slot):
    slot = native_slot
    f0 = F0BindingFixture(slot)
    captured, release = threading.Event(), threading.Event()

    def wait_before_reply():
        captured.set()
        assert release.wait(4)

    f0.before_reply = wait_before_reply
    with worker(slot, private_f0=f0.bind) as actor:
        start_f0(slot, actor)
        wire.send(actor.channel, {"op": "initialize", "request_id": INITIALIZE, "nonce": slot.cfg["nonce"]})
        try:
            assert captured.wait(4)
            actor.channel.shutdown(socket.SHUT_RDWR)
        finally:
            release.set()
        with pytest.raises(OSError):
            actor.done.result(4)
    assert f0.initialized["request_id"] == INITIALIZE and f0.sample is not None
    assert f0.closed is None
    assert [call for call, _ in slot.env.calls] == ["construct", "reset", "close"]


def test_private_cleanup_failure_does_not_repeat_native_free(native_slot):
    slot = native_slot
    f0 = F0BindingFixture(slot)
    slot.env.close_error = RuntimeError("fixture native free is unconfirmed")
    with worker(slot, private_f0=f0.bind) as actor:
        start_f0(slot, actor)
        request(slot, actor, "initialize", INITIALIZE)
        wire.send(actor.channel, {"op": "close", "request_id": CLOSE, "nonce": slot.cfg["nonce"]})
        assert wire.receive(actor.channel)["kind"] == "FATAL"
        with pytest.raises(RuntimeError, match="fixture native free is unconfirmed"):
            actor.done.result(4)
    assert f0.closed is None
    assert [call for call, _ in slot.env.calls] == ["construct", "reset", "close"]
