"""CPU source-call tests across native HTTP dispatch, Root permits, Provider and Local.

The tiny Local encoder/core/scan and G2 Provider run. VAE/model kernels and
physical boundary facts are injected. No simulator or checkpoint is opened.
"""
from dataclasses import asdict, replace
from types import MethodType, SimpleNamespace
import hashlib
import time

import pytest

from cosmos_framework.data.generator.action.utils.static_task_text import StaticTaskTextRecipe
from cosmos_framework.inference.g2_native_policy import NativeG2Authority
from cosmos_framework.inference.robocasa_m3_prediction import GOALS, PREDICTIONS
from cosmos_framework.inference.robocasa_session_transactions import SessionLease, digest, json_bytes
from cosmos_framework.inference.robocasa_session_transactions_test import payload, registration
from cosmos_framework.inference.robocasa_transaction_client import NativeSettlementError, TransactionPolicyClient
from cosmos_framework.scripts.g2_policy_server_test import setup
from cosmos_framework.scripts.robocasa_transactions_b1_test import DirectTransport
from cosmos_framework.simulation.robocasa.eval_v2_transactions import PolicyTransport


class NativeCase:
    def __init__(self, monkeypatch, root, tmp_path, caps):
        from g2.language.initial_context import InitialLanguageRecipe, goal_language_recipe
        from g2.online.spatial_provider import LiveSpatialProvider
        from g2.tests.test_online_spatial_provider import FixtureEncoder, SOURCE, _publish, _recipe
        from policy_runtime.tests import test_m3_root as fixture

        self.fixture = fixture
        self.obj, self.actor, self.runtime, self.hooks, _ = setup(monkeypatch, batch=True, slots=1)
        self.path = tmp_path / "g2-online-c3-test"
        self.source_sha = SOURCE
        self.publish_views = _publish
        self.view_recipe = _recipe()
        self.encoder = FixtureEncoder()
        self.encoder.close = lambda: None
        self.provider = self.runtime.provider = LiveSpatialProvider(tmp_path, self.view_recipe, self.encoder, max_views=4)
        resource = self.publish_views(self.path, frame=0)
        identity = resource.identity
        self.text_recipe = goal_language_recipe()
        # Preserve the actual frozen canvas/sample validator and tokenizer code path.
        from cosmos_framework.inference.robocasa_composite_visual import prepare_robocasa_composite_frame
        import torch

        canvas = prepare_robocasa_composite_frame(torch.zeros(3, 256, 512, dtype=torch.uint8), 256)
        native = self.obj.g2_native_authority = SimpleNamespace(
            text_recipe=StaticTaskTextRecipe(17, 20, *canvas.padded_single_frame.shape[-2:], self.hooks.tokenizer_identity),
            initial_language_recipe_id=InitialLanguageRecipe().recipe_id,
            state15_recipe_id=identity.state15_recipe_id,
            data_identity=identity.data_version,
            alignment_version=identity.alignment_version,
            validate_state=NativeG2Authority.validate_state,
        )
        native.validate_sample = MethodType(NativeG2Authority.validate_sample, native)
        self.obj.model.vlm_processor = self.obj.model
        self.obj.enable_m3(caps)
        self.http = DirectTransport(self.obj)
        self.coordinator = TransactionPolicyClient(
            "http://cpu", transport=self.http, batch_profile=True, max_batch_size=1, timeout_s=5,
        )
        self.lease = self.coordinator.register(registration(capabilities=sorted(caps)), "cpu-owner")
        assert len(self.lease) == len(SessionLease.__dataclass_fields__) == 11
        assert self.coordinator.registration_ack["capabilities"] == sorted(caps)
        previous, self.owner = fixture.authority_for(self.lease, native_scene=f"scene-{self.lease['episode_id']}")
        self.permit = root.SequencePermit(
            origin=previous.origin, budget=fixture.BUDGET, deadline=time.monotonic() + 30,
            clock_domain=self.actor.clock_domain, proof_reader=self.read,
        )
        self.permit.verify_origin(self.lease, self.actor.protocol)
        self.permit.bind_host(fixture.CALLER[-1], caps)
        self.obj.install_m3(self.permit, self.lease)
        self.transport = PolicyTransport(
            {"server_url": "http://cpu", "predict_timeout_s": 5, "max_infer_batch_size": 1},
            self.coordinator.registration_ack, time.monotonic() + 30, transport=self.http, media_transport=self.http,
        )
        assert self.transport.negotiate_m3(caps) == caps
        self.transport.local.begin(0)
        self.plan = self.permit.submit_sequence(fixture.sequence(self.permit), fixture.CALLER)["plan_ref"]
        self.run = self.activate(0, "run-a")
        self.context = self.wire = None

    def read(self, kind, lookup):
        proof = self.actor.read_m3_proof(kind, lookup)
        return self.owner(kind, lookup) if proof is None else proof

    def activate(self, ordinal, run_id, handoff=None):
        instruction = ("Navigate to the fridge.", "Close the fridge door.")[ordinal]
        stable_proof = {
            "available_publication": {"S": self.permit.F // 20 * 20},
            "role_binding_ref": self.permit.receipts.put("RoleBinding", {
                "native_scene_id": self.permit.origin["native_scene_id"],
                "task_set": {"binding_status": "BOUND", "entity_ids": ["entity_7"]},
            }),
            "selection_policy_ref": self.owner.publish("SelectionPolicy", {
                "top_variant": "without_robot", "recipe_id": self.view_recipe["recipe_id"],
            }),
            "text_recipe_ref": self.permit.receipts.put("GoalTextRecipe", self.text_recipe),
            "effective_text_ref": self.permit.receipts.put("EffectiveGoalText", {
                "schema": "g2_goal_language_record_v1", "spatial_frame": self.permit.F // 20 * 20,
                "original_instruction": instruction, "augmented_instruction": instruction, "recipe": self.text_recipe,
            }),
            "original_instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        }
        return self.fixture.activate(
            self.permit, self.owner, self.plan, ordinal, run_id, stable_proof=stable_proof, handoff_ref=handoff,
        )

    def request(self):
        F, L = self.permit.F, self.permit.L
        pub = self.fixture.publication_at(self.permit, self.owner, F)
        resource = self.publish_views(self.path, frame=pub["S"], episode=self.lease["episode_id"])
        pub.update(source_sha256=self.source_sha, views_ref={
            "artifact_id": resource.source["path"], "sha256": resource.source["sha256"],
        })
        self.owner.publish("PublicationAtS", pub, lower_ref=pub["views_ref"])
        self.context = self.permit.context_for(
            self.run.id, self.permit.generation,
            observation=self.fixture.observation_at(self.permit, self.owner, F),
            publication=pub, prompt=self.run.context["effective_instruction"], condition_signature="a" * 64,
        )
        identity = replace(resource.identity, decision_frame=F, logical_state_frame=pub["S"],
                           subtask_id=self.run.scope["subtask_id"], task_binding_id=self.run.context["task_binding_id"])
        value = payload(self.lease, F, L, 7)
        value["local_memory"]["reset"] = False
        value.update(prompt=self.run.context["effective_instruction"], g2={
            "identity": asdict(identity), "static_text": {"kind": "m3_1_goal_context_ref_v1", **self.context},
            "top_variant": "without_robot", "spatial_source": resource.source,
        })
        return value

    def prediction_identity(self):
        return self.permit.prediction_identity(self.context)

    def observe(self, phase, entry):
        key, raw = entry["request_key"], entry["payload_sha256"]
        if phase == "request":
            self.wire = entry.copy()
            self.permit.authorize_dispatch(
                self.context, request_key=key, payload_sha256=raw, deadline=entry["deadline"],
                frontier=entry["frontier"], prediction=entry["m3_prediction"],
            )
        elif phase in ("aborted", "rejected"):
            self.permit.rejected_dispatch(key, raw, entry["settlement_ref"])
        elif phase in ("admitted", "commit"):
            self.permit.admit_dispatch(key, raw)
        elif phase == "delivery_ack":
            self.permit.settled(key, raw, disposition="acknowledged", local_frontier=entry["frontier"],
                                publication_ref=entry["model_publication_ref"])

    def post(self, value):
        cap = min(time.monotonic() + 6, self.run.reservation.deadline_ns / 1e9 - 0.001)
        with self.transport.m3_run(self), self.transport.controlled_run(deadline=cap, observe=self.observe, on_retry=None):
            return self.transport.post("http://cpu/predict", json=value, timeout=4).json()

    def replan(self, name, switch=False):
        permit = self.permit
        F, L = permit.F, permit.L
        retired = permit.generation
        permit.begin_pause(self.plan, name, self.fixture.CALLER)
        cut = SimpleNamespace(
            pause_id=name, observation=SimpleNamespace(completed_frontier=F, observation_id=f"obs-{F}"),
            retired_permit_generation=retired, lease_identity_sha256=permit.origin["lease_identity_sha256"],
            scope=SimpleNamespace(run_id=self.run.id), official_horizon=64, deadline_ns=self.run.reservation.deadline_ns,
            sha256="c" * 64, prefix_sha256="d" * 64, suffix_sha256="e" * 64,
            stop_frontier=F, remaining_actions=64-F, suffix=(),
        )
        _, _, disposition = permit.pause_at_frontier(self.run.id, cut, (F, L))
        permit.confirm_pause(self.run.id, SimpleNamespace(
            cut_sha256=cut.sha256, history_sha256="f" * 64, predecessor_key=self.wire["request_key"],
            ticket_disposition=disposition,
        ), cut)
        mode = "switch_goal" if switch else "replan"
        args = {"target_ordinal": 1} if switch else {}
        resumed, accepted = permit.begin_resume(self.plan, name, "resume-" + name, self.fixture.CALLER, mode, **args)
        assert accepted
        permit.resumed(self.run.id, SimpleNamespace(
            permit_generation=resumed["permit_generation"], cut_sha256=cut.sha256,
            command_id=resumed["command_id"], mode="replan", start_frontier=F, grant=None,
        ))

    def close(self):
        try:
            self.transport.close()
        finally:
            assert self.actor.close()
            self.provider.close()


@pytest.fixture
def make_case(monkeypatch, tmp_path):
    root = pytest.importorskip("policy_runtime.m3")
    cases = []
    def create(caps=frozenset((GOALS, PREDICTIONS))):
        case = NativeCase(monkeypatch, root, tmp_path, caps)
        cases.append(case)
        return case
    yield create
    for case in cases:
        case.close()


def test_native_same_f_and_real_partial_local_consumption(make_case):
    c = make_case()
    initial = c.post(c.request())
    assert len(c.obj.calls) == 1 and c.obj.model.encoded == c.obj.model.scan_calls == 0
    c.replan("f0")
    zero = c.post(c.request())
    assert initial["request_key"] != zero["request_key"]
    assert zero["m3_prediction"]["predecessor_key"] == initial["request_key"]
    assert zero["local_memory"]["committed_read_only"] is True
    assert c.obj.model.encoded == c.obj.model.scan_calls == 0
    with pytest.raises(ValueError, match="current generation"):
        c.actor.result(c.lease, initial["request_key"], initial["payload_sha256"])
    c.fixture.take(c.permit, c.run, 5)
    c.replan("partial-f5")
    five = c.post(c.request())
    assert c.obj.model.encoded == 5 and c.obj.model.scan_calls == 1
    assert five["local_memory"]["adapted_steps"] == 5 and c.permit.L == 5
    snap = c.obj.local_memory_adapter.snapshot
    publication = c.read("ModelPublicationV1", five["model_publication_ref"])
    assert publication["history_source_steps"] == list(range(5)) and publication["L_after"] == 5
    selection = c.permit.receipts.get("ProviderSelectionV1", publication["provider_selection_ref"])
    condition = c.read("ActualPolicyConditionV1", publication["actual_condition_ref"])
    assert selection["ticket"]["request_key"] == five["request_key"]
    assert condition["ticket"] == selection["ticket"] and sorted(c.encoder.decoded) == [17, 37]
    c.replan("reuse-f5")
    read = c.post(c.request())
    assert read["local_memory"]["encoded_steps"] == 0 and read["local_memory"]["committed_read_only"] is True
    assert c.obj.local_memory_adapter.snapshot.fast[c.lease["session_id"]] is snap.fast[c.lease["session_id"]]
    assert c.obj.local_memory_adapter.snapshot.visual[c.lease["session_id"]] is snap.visual[c.lease["session_id"]]
    assert c.obj.model.encoded == 5 and c.obj.model.scan_calls == 1


def test_native_capability_and_forged_locator_before_local(make_case):
    c = make_case(frozenset((GOALS,)))
    value = c.request()
    invalid = {**value, "prompt": "untrusted text"}
    with pytest.raises(NativeSettlementError) as reported:
        c.post(invalid)
    assert reported.value.verified and reported.value.value["disposition"] == "rejected"
    assert c.permit._prediction_generation == 0
    assert len(c.obj.calls) == c.obj.model.encoded == 0
    assert c.actor.read_m3_proof("NativeSettlement", reported.value.value["settlement_ref"])["admitted"] is False


def test_native_abort_generation_and_exact_budget_replay(make_case):
    c = make_case()
    value = c.request()
    c.http.drop.add("/v2/inference/ack")
    delivered = c.post(value)
    assert len(c.obj.calls) == 1 and "/v2/inference/ack" in c.http.dropped
    assert delivered["m3_prediction"]["prediction_generation"] == 1
    record = {**value, "m3_prediction": delivered["m3_prediction"]}
    now = c.actor.clock()
    with pytest.raises(ValueError, match="original budget"):
        c.actor.submit(c.lease, record, budget={
            "clock_domain": c.actor.clock_domain, "started_at": now, "deadline": now + 4,
        })
    c.replan("try")
    def fail(*_):
        raise ArithmeticError("precommit model failure")
    c.obj.before_sample = fail
    with pytest.raises(NativeSettlementError) as fault:
        c.post(c.request())
    assert fault.value.verified and fault.value.value["disposition"] == "aborted"
    assert c.permit._prediction_generation == 2 and c.permit.L == 0
    c.obj.before_sample = lambda *_: None
    c.replan("after-proven-abort")
    later = c.post(c.request())
    assert later["m3_prediction"]["predecessor_key"] == fault.value.value["request_key"]
    assert later["m3_prediction"]["prediction_generation"] == 3


def test_actual_media_reservation_key_matches_negotiated_prediction(make_case):
    c = make_case()
    c.transport.strict_media = True
    c.transport.settings["save_generated_video"] = "all"
    c.actor.decode_media = lambda _candidate: b""
    c.actor.media_drain_timeout_s = 5
    captured = []
    original = c.actor.reserve_media
    def reserve(lease, key, raw, replan, frontier, *, m3_prediction):
        captured.append((key, raw, frontier, m3_prediction))
        return original(lease, key, raw, replan, frontier, m3_prediction=m3_prediction)
    c.actor.reserve_media = reserve
    result = c.post(c.request())
    assert captured == [(result["request_key"], result["payload_sha256"], 0, result["m3_prediction"])]
    wrong = digest({"protocol": c.actor.protocol, **{
        k: v for k, v in c.lease.items() if k != "capability"
    }, "frontier": 0})
    with pytest.raises(ValueError, match="request identity"):
        original(c.lease, wrong, result["payload_sha256"], 0, 0, m3_prediction=result["m3_prediction"])



def test_committed_f32_switch_joins_new_stable_goal_without_local_update(make_case):
    c = make_case()
    c.post(c.request())
    c.fixture.take(c.permit, c.run, 16)
    c.post(c.request())
    c.fixture.take(c.permit, c.run, 32)
    before = c.post(c.request())
    c.replan("target-change", switch=True)
    previous_run = c.run
    c.permit.finish_run(previous_run.id, {
        "scope": previous_run.scope, "completed_frontier": 32, "consumed_frontier": 32,
        "execution": "stopped", "reason": "managed_goal_switch", "reconciliation": "confirmed",
    }, None)
    c.run = c.activate(1, "run-b", handoff=c.permit.snapshot()["handoff_ref"])
    snap = c.obj.local_memory_adapter.snapshot
    counts = c.obj.model.encoded, c.obj.model.scan_calls
    after = c.post(c.request())
    assert after["request_key"] != before["request_key"]
    assert after["m3_prediction"]["predecessor_key"] == before["request_key"]
    assert after["m3_prediction"]["activation_id"] != before["m3_prediction"]["activation_id"]
    assert after["m3_prediction"]["revision"] == 2
    assert after["local_memory"]["committed_read_only"] is True
    assert (c.obj.model.encoded, c.obj.model.scan_calls) == counts == (32, 2)
    assert c.obj.local_memory_adapter.snapshot.fast[c.lease["session_id"]] is snap.fast[c.lease["session_id"]]
    assert c.obj.local_memory_adapter.snapshot.visual[c.lease["session_id"]] is snap.visual[c.lease["session_id"]]
    before_proof, after_proof = (
        c.read("ModelPublicationV1", reply["model_publication_ref"]) for reply in (before, after)
    )
    assert before_proof["stable_goal_key"] != after_proof["stable_goal_key"]
    assert after_proof["history_source_steps"] == []


def test_m3_1_uses_actual_v1_key_while_resolving_typed_goal(make_case):
    c = make_case(frozenset((GOALS,)))
    value = c.request()
    value["local_memory"]["reset"] = True  # Stock v1 F0 before its negotiated lazy boundary.
    result = c.post(value)
    identity = {key: value for key, value in c.lease.items() if key != "capability"}
    old = {"protocol": c.actor.protocol, **identity, "frontier": 0}
    assert result["request_key"] == hashlib.sha256(json_bytes(old)).hexdigest()
    assert "m3_prediction" not in result
    assert result["local_memory"]["replay"] is False
    assert c.read("ModelPublicationV1", result["model_publication_ref"])["reset"] is False



def test_server_generation_admission_and_unknown_partial_abort_stay_fenced(make_case):
    c = make_case()
    initial = c.request()
    c.http.drop.add("/v2/inference")
    first = c.post(initial)
    assert c.obj.model.scan_calls == 0 and len(c.obj.calls) == 1 and "/v2/inference" in c.http.dropped
    c.fixture.take(c.permit, c.run, 5)
    value = c.request()
    correct = c.prediction_identity()

    def submit(update, prediction):
        start = c.actor.clock()
        return c.actor.submit(c.lease, {**update, "m3_prediction": prediction}, budget={
            "clock_domain": c.actor.clock_domain, "started_at": start, "deadline": start + 4,
        })

    with pytest.raises(ValueError, match="invalid native M3 generation"):
        submit(value, {**correct, "predecessor_key": "0" * 64})
    bad_rows = value["local_memory"]["evidence"][:-1] + [value["local_memory"]["evidence"][0]]
    with pytest.raises(ValueError, match="real contiguous Local history"):
        submit({**value, "local_memory": {**value["local_memory"], "evidence": bad_rows}}, correct)
    assert c.obj.model.scan_calls == 0 and c.obj.model.encoded == 0

    def fail(*_):
        raise ArithmeticError("after actual partial Local preparation")

    c.obj.before_sample = fail
    with pytest.raises(RuntimeError, match="HTTP 409"):
        c.post(value)
    assert c.obj.model.encoded == 5 and c.obj.model.scan_calls == 1
    assert c.actor._m3_last[c.lease["session_id"]].m3_settlement is None
    assert c.obj.local_memory_adapter.snapshot.fast[c.lease["session_id"]].consumer_step == 0
    with pytest.raises(RuntimeError, match="explicit End"):
        submit(value, {**correct, "prediction_generation": correct["prediction_generation"] + 1,
                       "predecessor_key": first["request_key"]})
    assert c.obj.model.encoded == 5 and c.obj.model.scan_calls == 1


def test_composed_c1_local_c2_actor_native_ack_consumes_five_rows(make_case):
    """Runs in the isolated exact C1/C2/Child composition as well as MAIN's checkout."""
    from base64 import b64decode
    from threading import Lock

    import numpy as np
    import torch

    from g2.online.view_encoder import decode_rgb
    from policy_runtime.runner import _ActorRun, _Run

    c = make_case()
    local = c.transport.local
    if not hasattr(local, "m3_payload"):
        pytest.skip("C1's pinned Child loop patch is not composed in this checkout")
    c.obj.local_memory_adapter.decode_image = lambda value: torch.from_numpy(
        decode_rgb(b64decode(value)).copy()
    ).permute(2, 0, 1)
    runtime = SimpleNamespace(
        _episode=object(), _m3=c.permit, _lock=Lock(), _completed=0, _consumed=0, _transport=c.transport,
        _lease_sha=c.permit.origin["lease_identity_sha256"], _m3_emit=lambda *args, **kwargs: None,
    )
    deadline = c.run.reservation.deadline_ns / 1e9 - 0.001
    native_run = _Run(
        "user:conversation", b"{}", c.run.scope, "cpu", time.monotonic(), 0, deadline, c.fixture.BUDGET,
        state="running", managed={"generation": c.permit.generation, "activation": c.run.context},
    )
    control = _ActorRun(runtime, native_run, [])

    def post():
        record = c.request()
        record["local_memory"] = local.m3_payload(0, frontier=c.permit.F)
        native_run.managed.update(context=c.context, generation=c.permit.generation)
        runtime._completed = c.permit.F
        with c.transport.m3_run(control), c.transport.controlled_run(
            deadline=deadline, observe=control.transaction, on_retry=control.retried
        ):
            result = c.transport.post("http://cpu/predict", json=record, timeout=4).json()
        assert native_run.transaction == "delivery_ack"
        local.require_m3_commit(0, frontier=c.permit.F)
        return result

    first = post()
    c.fixture.take(c.permit, c.run, 5)
    for i in range(5):
        local.record_completed(0, np.full((256, 512, 3), i + 1, dtype=np.uint8), [i / 64] * 15, source_step=i)
    assert local.frontiers(0) == (5, 0)
    c.wire = {"request_key": first["request_key"]}
    c.replan("composed-f5")
    second = post()
    assert local.frontiers(0) == (5, 5) and second["local_memory"]["adapted_steps"] == 5
    c.wire = {"request_key": second["request_key"]}
    c.replan("composed-read-f5")
    third = post()
    assert third["local_memory"]["committed_read_only"] is True
    assert c.obj.model.encoded == 5 and c.obj.model.scan_calls == 1
