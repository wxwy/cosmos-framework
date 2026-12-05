"""CPU checks for the opt-in native Policy witness on the actual batch seam."""

import json
import signal
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.inference import w7_policy_source as witness
from cosmos_framework.inference.local_memory_state import CachedMemoryResponse
from cosmos_framework.inference.robocasa_m3_prediction import policy_context
from cosmos_framework.inference.robocasa_session_transactions import digest, json_bytes
from cosmos_framework.scripts.robocasa_transactions_b1_test import server, service
from cosmos_framework.simulation.robocasa.closed_loop_eval import compose


def inputs(i):
    F, S = (48, 40) if i == 0 else (144, 140)
    assignment = {"episode_id": f"episode-{i}", "session_id": f"session-{i}", "server_epoch": "epoch"}
    identity = {"run_id": f"run-{i}", "scene_id": f"scene-{i}", "episode_id": assignment["episode_id"]}
    ticket = {
        "F": F, "request_key": f"{i + 1:064x}", "payload_sha256": f"{i + 8:064x}",
        "lease_identity_sha256": digest(assignment),
        "policy_session_id": assignment["session_id"], "server_epoch": assignment["server_epoch"],
    }
    request = {
        "image": f"rgb-{i}", "state": [-0.15] * 15, "prompt": "Navigate", "domain_name": "robocasa",
        "image_size": 256,
    }
    context = SimpleNamespace(
        verified={
            "ticket": ticket, "scope": identity, "available_publication": {"S": S},
            "origin_ref": {}, "prediction_context_ref": {}, "stable_goal_key": "a" * 64,
        },
        condition=None, local_before=F - 16, publication=None,
    )
    update = SimpleNamespace(
        memory=SimpleNamespace(
            previous=SimpleNamespace(consumer_step=F - 16), replacement=SimpleNamespace(consumer_step=F),
            replay=False, telemetry={"adapted_steps": 16},
        ),
        encoded_steps=16, visual_replacement=SimpleNamespace(last_source_steps=range(F - 16, F)),
    )
    response = {
        "assignment": assignment, "request_key": ticket["request_key"], "payload_sha256": ticket["payload_sha256"],
        "frontier": F, "m3_prediction": {"run_id": identity["run_id"]},
        "native_batch": {"id": "batch", "size": 2, "index": i},
        "model_publication_ref": {"artifact_id": f"native/published-{i}", "sha256": "e" * 64},
    }
    cache = CachedMemoryResponse(ticket["request_key"], ticket["payload_sha256"], json_bytes(response))
    return SimpleNamespace(payload=request, m3_context=context), update, cache


@pytest.mark.parametrize("fault", ["none", "off", "snapshot", "batch_order", "write", "full"])
def test_batch_snapshot_and_policy_witness_keep_the_original_result(tmp_path, monkeypatch, fault):
    obj = service(monkeypatch)
    cases = [inputs(i) for i in range(2)]
    tickets, updates, caches = zip(*cases, strict=True)
    captured_at_model = []
    result_calls = []
    images = {}
    for i in range(2):
        gradient = np.arange(256, dtype=np.uint8)[:, None]
        left, wrist = np.zeros((256, 256, 3), dtype=np.uint8), np.zeros((256, 256, 3), dtype=np.uint8)
        left[:, :, i] = gradient
        wrist[:, :, 2] = 255 - gradient
        image = compose(
            {"robot0_agentview_left_image": left, "robot0_eye_in_hand_image": wrist},
            camera_set="left_wrist",
        )
        images[f"rgb-{i}"] = torch.from_numpy(image.copy()).permute(2, 0, 1)
    monkeypatch.setattr(server, "_decode_base64_png_to_rgb_uint8", images.__getitem__)

    prepare = obj._prep_policy_item

    def different_future(req):
        prep = prepare(req)
        prep["video_padded"][:, 1:].fill_(9)
        return prep

    obj._prep_policy_item = different_future
    action_input = obj._build_action_input
    num_rows = 0

    def assemble(state):
        nonlocal num_rows
        num_rows += 1
        result = action_input(state)
        result[0, 6] = 0.3125 * num_rows
        return result

    obj._build_action_input = assemble

    @contextmanager
    def condition(reqs, _preps):
        yield {"fixture_global": [40, 140]}
        for ticket in tickets:
            verified = ticket.m3_context.verified
            ticket.m3_context.condition = {
                "ticket": verified["ticket"],
                "effective_text_sha256": "a" * 64,
                "g2_identity": {
                    "decision_frame": verified["ticket"]["F"], "logical_state_frame": verified["available_publication"]["S"],
                },
                "verified_context_ref": {}, "provider_selection_ref": {},
            }

    obj._g2_generation_context = condition
    original_prefixes = object()
    obj._transaction_prefixes = lambda values, *, batch: {"fixture_local": original_prefixes}

    def generate(batch, **kwargs):
        assert kwargs["fixture_local"] is original_prefixes and kwargs["fixture_global"] == [40, 140]
        result_calls.append(kwargs["seed"])
        for action, projection in zip(batch["action"], batch["video"], strict=True):
            captured_at_model.append((
                action[0][0, :15].numpy().astype("<f4").tobytes(),
                projection[0][:, 0].numpy().tobytes(),
            ))
            action[0][0, :15].fill_(0)
            projection[0][:, 0].fill_(0)
        return {"action": [torch.zeros(1, 17, 64), torch.zeros(1, 17, 64)]}

    obj.model.generate_samples_from_batch = generate
    output_dir = tmp_path / "policy"
    output_dir.mkdir(mode=0o700)
    recorder = None if fault == "off" else witness.PolicyWitness(output_dir, native_inputs=True)
    obj.transactions = SimpleNamespace(recording_source=recorder, media_room=lambda: (0, 0))
    if fault == "snapshot":
        def unavailable(*_):
            raise OSError("fixture snapshot failure")
        monkeypatch.setattr(witness.CapturedInputs, "snapshot_batch", unavailable)
    try:
        with policy_context(tickets):
            output = obj._transaction_batch([t.payload for t in tickets], updates)
        assert result_calls == [[7, 7]] and num_rows == 2
        assert output.actions == [[[0.5] * 15] * 16] * 2
        assert not list(output_dir.iterdir())  # The pre-model snapshot has not committed.
        if recorder is None:
            assert output.recorded_inputs is None
            return
        if fault == "write":
            save = recorder._save

            def fail_row(name, raw):
                if name != witness.NATIVE_STATUS:
                    raise OSError("fixture disk failure")
                return save(name, raw)

            monkeypatch.setattr(recorder, "_save", fail_row)
        if fault == "full":
            entered, released = Event(), Event()
            save_row = recorder._write_native_row

            def hold(*args):
                entered.set()
                assert released.wait(2)
                return save_row(*args)

            monkeypatch.setattr(recorder, "_write_native_row", hold)
            recorder.offer(caches, output.recorded_inputs)
            try:
                assert entered.wait(2)
                for _ in range(5):
                    recorder.offer(caches, output.recorded_inputs)
                assert len(recorder.pending) == 4
            finally:
                released.set()
        else:
            recorder.offer(caches[::-1] if fault == "batch_order" else caches, output.recorded_inputs)
            if fault == "none":
                recorder.offer(caches, output.recorded_inputs)  # Identical committed retry.
    finally:
        if recorder is not None:
            recorder.close()

    assert not recorder.thread.is_alive()
    status = json.loads((output_dir / witness.NATIVE_STATUS).read_bytes())
    assert status["status"] == ("complete" if fault == "none" else "incomplete")
    if fault in ("snapshot", "batch_order", "write"):
        assert status["rows"] == 0 and len(list(output_dir.iterdir())) == 1
        return
    assert status["rows"] == 2 and len(list(output_dir.iterdir())) == 3
    if fault == "full":
        assert "queue_unavailable" in status["faults"]
    for i, ((state, frame), cache) in enumerate(zip(captured_at_model, caches, strict=True)):
        row = json.loads((output_dir / (witness.row_key(json.loads(cache.body)) + ".json")).read_bytes())["input"]
        assert row["identity"]["F"] == (48, 144)[i] and row["identity"]["S"] == (40, 140)[i]
        assert row["identity"]["request_key"] == tickets[i].m3_context.verified["ticket"]["request_key"]
        assert row["native_batch"]["index"] == i and row["committed_response_sha256"] == witness.digest(cache.body)
        assert row["effective_text_sha256"] == "a" * 64
        assert bytes.fromhex(row["state15"]["bytes_hex"]) == state
        assert row["state15"]["values"][6] == 0.3125 * (i + 1)
        assert row["first_frame"]["sha256"] == witness.digest(frame)
    assert captured_at_model[0][1] != captured_at_model[1][1]


def test_optional_witness_drains_on_existing_policy_termination(monkeypatch):
    terminated = []
    close = []
    handler = {}

    class Server:
        def __init__(self, *_):
            pass

        def serve_forever(self):
            handler[signal.SIGTERM](signal.SIGTERM, None)

        def server_close(self):
            close.append("server")

    monkeypatch.setattr(server, "ThreadingHTTPServer", Server)
    monkeypatch.setattr(server, "get_local_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(signal, "getsignal", lambda *_: signal.SIG_DFL)
    monkeypatch.setattr(signal, "signal", lambda sig, f: handler.update({sig: f}))
    monkeypatch.setattr(signal, "raise_signal", terminated.append)
    recording = SimpleNamespace(native_inputs=True, close=lambda: close.append("witness"))
    server._serve_http(
        SimpleNamespace(host="127.0.0.1", port=12345),
        SimpleNamespace(
            cfg=SimpleNamespace(experiment_name="", num_steps=2, guidance=1.0, fps=20, action_chunk_size=16,
                                max_action_dim=64, dump_dir=None, dump_every=1, http_400_on_error=True),
            raw_action_dim=15, transactions=SimpleNamespace(recording_source=recording),
        ),
    )
    assert close == ["witness", "server"]
    assert terminated == [signal.SIGTERM] and handler[signal.SIGTERM] is signal.SIG_DFL
