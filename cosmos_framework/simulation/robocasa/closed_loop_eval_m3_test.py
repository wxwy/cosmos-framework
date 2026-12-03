"""CPU tests of the stock Child loop using the accepted W1 physical entry."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cosmos_framework.simulation.robocasa.closed_loop_eval import PolicyEpisodeState, run_policy
from cosmos_framework.simulation.robocasa.eval_utils import canonicalize_raw15_for_env
from cosmos_framework.simulation.robocasa.eval_v2_transactions import AssignedLocalMemoryClient
from environment.contracts import EnvironmentError, Request, Scope, SessionBinding, profile_digest
from environment.pause import PauseProof
from environment.robocasa import CAMERAS, STATE_FIELDS, RoboCasaEnvironment

LEASE = "12" * 32


def actions(generation):
    identity_6d = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    return [
        [0.0] * 5 + [(generation * 16 + row) / 128, 0.0, 0.0] + identity_6d + [0.0]
        for row in range(16)
    ]


class NativeFixture:
    """Only this CPU double is advanced through the actual accepted W1 adapter."""

    control_freq = 20
    action_spec = (np.full(12, -1.0), np.ones(12))

    def __init__(self):
        self.rows = []
        self.resets = 0
        self.before_step = lambda step: None
        self.fail_at = None

    def sample(self):
        raw = {k: np.full(n, len(self.rows), dtype=np.float64) for k, n in STATE_FIELDS}
        return {
            **raw,
            **{f"{cam}_image": np.full((256, 256, 3), len(self.rows), dtype=np.uint8) for cam in CAMERAS},
        }

    def reset(self):
        self.resets += 1
        return self.sample()

    def step(self, action):
        assert action.dtype == np.float32
        index = len(self.rows)
        self.before_step(index)
        self.rows.append(action.tobytes())
        if self.fail_at == index:
            raise RuntimeError("fixture lost physical completion")
        return self.sample(), 0.0, False, {}


class Conditions:
    def __init__(self):
        self.decisions = []
        self.completed = []
        self.reset_count = 0

    def reset(self, *args, **kwargs):
        self.reset_count += 1

    def decision(self, obs, *, frame, composite, local_memory):
        assert local_memory["consumer_step"] == frame
        self.decisions.append(frame)
        return {"prompt": "verified goal", "state": [0.0] * 15, "g2": {}}

    def record_completed(self, env, obs, *, source_frame, canonical_raw15, submitted_env12):
        assert source_frame + 1 == len(env.rows)
        self.completed.append(source_frame)


class BoundaryChanged(Exception):
    m3_boundary = "replan"


class LoopFixture:
    def __init__(self, *, limit=16, mode="resume", schedule="inflight"):
        self.native = NativeFixture()
        self.conditions = Conditions()
        self.edge = RoboCasaEnvironment(
            self.native, environment_id="test-native", canonicalize=canonicalize_raw15_for_env, reset=self.native.reset,
        )
        self.obs = self.edge.sample_reset(0)
        self.scope = Scope("test-native", self.edge.scene_id, "episode", "CloseFridge", "goal", 1, "run")
        self.local = AssignedLocalMemoryClient({"session_id": "test-session", "episode_id": "episode"})
        self.edge.begin(SessionBinding("episode", "test-session", LEASE))
        self.deadline_ns = self.edge.runtime._now_ns() + 60_000_000_000
        self.edge.begin_run(
            self.scope, lease_identity_sha256=LEASE, chunk_size=16, official_horizon=limit,
            deadline_ns=self.deadline_ns, action_steps=limit,
        )
        self.edge.enable_m3(self.scope, "cpu-activation")
        self.episode = PolicyEpisodeState()
        self.run = SimpleNamespace(managed={"w1_entered": True}, grant=None)
        self.settings = {"local_evidence_profile": "server_vae", "local_ttt_history_k": 16}
        self.limit, self.mode, self.schedule = limit, mode, schedule
        self.generation = 1
        self.pause_at = 15 if schedule == "last_inflight" else 4
        self.pause_status = None
        self.stop_pending = False
        self.cut = None
        self.continuation = None
        self.last_key = None
        self.commits = []
        self.receipts = []
        self.sent_grants = []
        self.events = []
        self.posts = []
        self.on_actions = []
        self.give_ack = True
        self.native.before_step = self.inflight_pause

    def request_pause(self):
        assert self.pause_status is None
        self.pause_status = self.edge.request_pause(self.scope, "pause")

    def inflight_pause(self, step):
        if self.schedule == "running_stop" and step == self.pause_at:
            self.edge.runtime.request_stop(self.edge.authority.control, self.scope)
            self.stop_pending = True
        if self.schedule in ("inflight", "last_inflight") and step == self.pause_at:
            self.request_pause()
            assert self.pause_status.state == "PAUSING" and self.pause_status.frontier == step

    def bound(self, g2):
        assert g2 is self.conditions

    def condition(self, g2, decision):
        if self.schedule == "condition" and self.pause_status is None:
            self.request_pause()

    def before_prediction(self, frontier, horizon, official_horizon):
        assert frontier == len(self.receipts)
        self.run.grant = None
        return True

    def stopping(self):
        return self.stop_pending

    def m3_boundary(self, *, frontier, stage):
        self.events.append((stage, frontier))
        assert frontier == len(self.receipts) == self.episode.frontier
        if self.schedule == "before_grant" and stage == "grant" and self.pause_status is None:
            self.request_pause()
        if self.schedule == "deadline" and stage == "before_action" and frontier == 5:
            raise TimeoutError("original deadline")
        if self.pause_status is None or self.cut is not None:
            return "continue"
        actual = self.edge.pause_status(self.scope, "pause")
        assert actual.state == "WAITING_W2" and actual.frontier == frontier
        self.cut = actual.cut
        if self.mode in ("stop", "end"):
            self.edge.runtime.request_stop(self.edge.authority.control, self.scope)
            return "stop"
        F, L = self.local.frontiers()
        assert F == frontier
        history = self.local.m3_payload(frontier=F)["evidence"]
        proof = PauseProof(
            "cpu-fixture-consumed", self.cut.sha256, L,
            "none" if self.last_key is None else "acknowledged",
            profile_digest({"history": history}), True, self.last_key,
        )
        assert self.edge.confirm_pause(self.scope, "pause", proof).state == "PAUSED"
        self.generation += 1
        self.continuation = self.edge.continue_pause(
            self.scope, "pause", "continue", proof=proof, permit_generation=self.generation,
            mode=self.mode, admit=self.admit if self.mode == "resume" else None,
        )
        self.run.grant = self.continuation.grant
        return self.mode

    def admit(self, *args):
        return True

    def grant_chunk(self, result, decision, frontier, rows, official_horizon):
        assert rows == 16 and official_horizon == self.limit
        if self.schedule == "grant_race" and self.pause_status is None:
            self.request_pause()
            assert self.m3_boundary(frontier=frontier, stage="grant") == "replan"
            raise BoundaryChanged()
        request = Request(LEASE, result["request_key"], result["payload_sha256"], frontier)
        self.run.grant = self.edge.bind_chunk(
            request, result["action"], admit=self.admit, permit_generation=self.generation, scope=self.scope,
        )
        return True

    def step(self, source_step, predicted, canonical, submitted):
        if self.schedule == "row_race" and source_step == 5 and self.pause_status is None:
            old = self.run.grant
            self.request_pause()
            # Match the Root Actor contract. Only a positively rejected physical entry
            # is allowed to replan or explicitly renew the old row.
            with pytest.raises(EnvironmentError, match="pause fences") as exc:
                self.edge.submit_native_step(source_step, predicted, canonical, submitted, grant=old)
            assert exc.value.code == "paused"
            if self.m3_boundary(frontier=source_step, stage="before_action") == "replan":
                raise BoundaryChanged()
        grant = self.run.grant
        result = self.edge.submit_native_step(source_step, predicted, canonical, submitted, grant=grant)
        assert not result.replayed
        self.receipts.append(result.receipt)
        self.sent_grants.append(grant)
        return result.native_result

    def unexpected_terminal(self):
        raise AssertionError("unexpected fixture terminal")

    def post(self, url, *, json, **kwargs):
        assert url == "http://fixture/predict"
        local = json["local_memory"]
        expected = self.local.m3_payload(frontier=len(self.native.rows))
        assert local == expected
        self.posts.append(local)
        F, L = self.local.frontiers()
        assert [evidence["source_step"] for evidence in local["evidence"]] == list(range(L, F))
        assert local["reset"] is False
        commit = {
            "session_id": local["session_id"], "episode_id": local["episode_id"], "consumer_step": F,
        }
        if self.give_ack:
            self.commits.append((L, F))
            self.local.acknowledge(0, commit)
        self.last_key = f"{len(self.posts):064x}"
        response = {
            "request_key": self.last_key, "payload_sha256": profile_digest(json),
            "action": actions(len(self.posts)), "local_memory": commit,
        }
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: response)

    def run_policy(self):
        return run_policy(
            self.native, server_url="http://fixture", image_size=256, action_horizon=16, max_steps=self.limit,
            latch=1, timeout=1, use_state=True, local_memory_client=self.local, initial_observation=self.obs,
            g2_runtime=self.conditions, g2_task="CloseFridge", g2_episode_index=0, g2_ep_meta={"lang": "original"},
            language_instruction="original", success_check=lambda env: False, control=self, http_client=self,
            on_action=lambda row: self.on_actions.append(row["source_step"]),
        )


def expected_env12(rows):
    return [canonicalize_raw15_for_env(np.asarray(row), False)[0].tobytes() for row in rows]


@pytest.mark.parametrize("schedule", ["inflight", "row_race"])
def test_fifth_real_row_then_exact_residual_resume(schedule):
    fixture = LoopFixture(schedule=schedule, mode="resume")
    assert fixture.run_policy() == (False, 16, "original")
    old, renewed = fixture.sent_grants[4:6]
    assert fixture.sent_grants[:5] == [old] * 5
    assert all(grant is renewed for grant in fixture.sent_grants[5:])
    assert old is not renewed and old.request == renewed.request
    assert (old.grant_generation, renewed.grant_generation, renewed.start_frontier) == (1, 2, 5)
    assert fixture.cut.prefix == tuple(fixture.receipts[:5])
    assert fixture.cut.observation.observation_id == fixture.receipts[5].command.observation_before
    assert fixture.cut.deadline_ns == fixture.deadline_ns and fixture.cut.remaining_actions == 11
    assert tuple(row.data for row in fixture.cut.suffix) == tuple(map(tuple, actions(1)[5:]))
    assert [item.command.chunk_index for item in fixture.receipts] == list(range(16))
    assert fixture.native.rows == expected_env12(actions(1))
    assert [row["consumer_step"] for row in fixture.posts] == [0]
    assert fixture.conditions.completed == fixture.on_actions == list(range(16))
    assert fixture.local.frontiers() == (16, 0)
    assert fixture.native.resets == fixture.conditions.reset_count == 1


@pytest.mark.parametrize("schedule", ["inflight", "row_race"])
def test_same_f5_replan_consumes_only_confirmed_prefix_once(schedule):
    fixture = LoopFixture(schedule=schedule, mode="replan")
    assert fixture.run_policy() == (False, 16, "original")
    assert [row["consumer_step"] for row in fixture.posts] == [0, 5]
    evidence = fixture.posts[1]["evidence"]
    assert [row["source_step"] for row in evidence] == list(range(5))
    for row, receipt in zip(evidence, fixture.receipts[:5], strict=True):
        assert row["executed_action"] == list(receipt.command.canonical_planned.data)
    assert fixture.commits == [(0, 0), (0, 5)]
    assert fixture.local.frontiers() == (16, 5)
    assert fixture.conditions.completed == fixture.on_actions == list(range(16))
    assert fixture.native.rows == expected_env12(actions(1)[:5] + actions(2)[:11])
    assert fixture.receipts[4].command.chunk_index == 4 and fixture.receipts[5].command.chunk_index == 0
    assert fixture.receipts[5].command.request.input_frontier == 5
    assert fixture.receipts[5].command.observation_before == fixture.cut.observation.observation_id
    assert fixture.native.resets == 1


@pytest.mark.parametrize("schedule", ["before_grant", "grant_race"])
def test_f0_replan_has_no_reset_and_old_unentered_rows_are_discarded(schedule):
    fixture = LoopFixture(limit=2, mode="replan", schedule=schedule)
    assert fixture.run_policy() == (False, 2, "original")
    assert [(x["consumer_step"], x["evidence"], x["reset"]) for x in fixture.posts] == [
        (0, [], False), (0, [], False),
    ]
    assert fixture.cut.prefix == () and fixture.cut.suffix == ()
    assert fixture.native.rows == expected_env12(actions(2)[:2])
    assert fixture.conditions.completed == [0, 1] and fixture.native.resets == 1


def test_late_pause_during_condition_preparation_precedes_dispatch():
    fixture = LoopFixture(limit=1, mode="replan", schedule="condition")
    assert fixture.run_policy() == (False, 1, "original")
    assert fixture.conditions.decisions == [0, 0] and fixture.cut.observation.completed_frontier == 0
    assert len(fixture.posts) == 1 and fixture.posts[0]["evidence"] == []
    assert fixture.native.rows == expected_env12(actions(1)[:1])


def test_completed_chunk_cannot_resume_empty_suffix():
    fixture = LoopFixture(limit=17, mode="resume", schedule="last_inflight")
    with pytest.raises(EnvironmentError, match="no admitted, acknowledged residual suffix"):
        fixture.run_policy()
    assert fixture.cut.observation.completed_frontier == 16 and fixture.cut.suffix == ()
    assert len(fixture.receipts) == 16 and len(fixture.posts) == 1


@pytest.mark.parametrize("mode", ["stop", "end"])
def test_terminal_intent_at_pause_preserves_actual_tail(mode):
    fixture = LoopFixture(mode=mode, schedule="inflight")
    assert fixture.run_policy() == (False, 5, "original")
    assert len(fixture.receipts) == 5 and len(fixture.posts) == 1
    assert fixture.local.frontiers() == (5, 0)
    assert fixture.conditions.completed == list(range(5)) and fixture.native.resets == 1


def test_deadline_boundary_and_unknown_action_never_invent_new_work():
    expired = LoopFixture(schedule="deadline")
    with pytest.raises(TimeoutError, match="original deadline"):
        expired.run_policy()
    assert len(expired.posts) == 1 and len(expired.receipts) == 5

    unknown = LoopFixture(schedule="none")
    unknown.native.fail_at = 5
    with pytest.raises(EnvironmentError, match="outcome is unknown"):
        unknown.run_policy()
    assert len(unknown.native.rows) == 6 and len(unknown.receipts) == 5 and len(unknown.posts) == 1
    assert unknown.local.frontiers() == (5, 0)
    assert unknown.edge.runtime.action_status(unknown.edge.authority.control, unknown.scope).reconciliation_required


def test_sparse_or_missing_local_ack_cannot_obtain_a_grant():
    sparse = LoopFixture(limit=1)
    sparse.settings["local_ttt_history_k"] = 4
    with pytest.raises(ValueError, match="H16/K16"):
        sparse.run_policy()
    assert sparse.posts == [] and sparse.native.rows == []

    no_ack = LoopFixture(limit=1)
    no_ack.give_ack = False
    with pytest.raises(RuntimeError, match="lacks the Local commit ACK"):
        no_ack.run_policy()
    assert len(no_ack.posts) == 1 and no_ack.run.grant is None and no_ack.native.rows == []


def test_private_local_payload_keeps_exact_unaliased_tail_and_legacy_f0_marker():
    local = AssignedLocalMemoryClient({"session_id": "s", "episode_id": "e"})
    local.begin()
    assert local.payload()["reset"] is True
    assert local.m3_payload(frontier=0)["reset"] is False
    local.acknowledge(0, {"session_id": "s", "episode_id": "e", "consumer_step": 0})
    local.record_completed(0, np.zeros((256, 512, 3), dtype=np.uint8), [0.25] * 15, source_step=0)
    body = local.m3_payload(frontier=1)
    body["evidence"][0]["executed_action"][0] = 123
    assert local.m3_payload(frontier=1)["evidence"][0]["executed_action"][0] == 0.25
    with pytest.raises(ValueError, match="exact contiguous"):
        local.m3_payload(frontier=0)
    assert json.loads(json.dumps(local.payload())) == local.m3_payload(frontier=1)


def test_running_stop_allows_only_the_real_inflight_row():
    fixture = LoopFixture(schedule="running_stop")
    assert fixture.run_policy() == (False, 5, "original")
    assert len(fixture.posts) == 1 and len(fixture.receipts) == 5
    assert fixture.conditions.completed == fixture.on_actions == list(range(5))
    assert fixture.local.frontiers() == (5, 0)


def test_v1_no_ttt_uses_the_unchanged_native_payload_and_actuator(monkeypatch):
    from cosmos_framework.simulation.robocasa import closed_loop_eval as native

    monkeypatch.setattr(native, "USE_BASE_ACTION", True)
    monkeypatch.setattr(native, "BASE_ENCODING", "raw")
    monkeypatch.setattr(native, "CAMERA_SET", "left_wrist")
    env = NativeFixture()
    sent = []

    def post(url, *, json, **kwargs):
        assert url == "http://fixture/predict"
        assert set(json) == {"image", "prompt", "domain_name", "image_size"}
        sent.append(json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"action": actions(1)})

    result = native.run_policy(
        env, server_url="http://fixture", image_size=256, action_horizon=16, max_steps=2, latch=1,
        timeout=1, initial_observation=env.sample(), success_check=lambda env: False,
        language_instruction="original", http_client=SimpleNamespace(post=post),
    )
    assert result == (False, 2, "original")
    assert env.rows == expected_env12(actions(1)[:2]) and env.resets == 0 and len(sent) == 1
