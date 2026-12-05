"""Actual Policy transaction and owner lifecycle CPU probes."""

from types import SimpleNamespace

import pytest

from cosmos_framework.inference.robocasa_m3_deployment import PolicyM3Owner
from cosmos_framework.inference.robocasa_m3_prediction import GOALS, PREDICTIONS
from cosmos_framework.inference.robocasa_session_transactions import digest, json_bytes
from cosmos_framework.inference.robocasa_session_transactions_test import registration
from cosmos_framework.inference.robocasa_transaction_client import TransactionPolicyClient
from cosmos_framework.scripts.g2_policy_server_test import setup
from cosmos_framework.scripts.robocasa_transactions_b1_test import DirectTransport

CAPS = sorted((GOALS, PREDICTIONS))


def policy_service(monkeypatch):
    service, actor, _, _, provider = setup(monkeypatch, batch=True, slots=1)
    service.g2_native_authority = SimpleNamespace()
    # Installation is a local Provider bind. The live Provider path is
    # exercised separately across the actual Root and Policy processes.
    provider.install_m3 = lambda owner: None
    provider.selection_for = lambda key: None
    client = TransactionPolicyClient(
        "http://cpu", timeout_s=3, transport=DirectTransport(service), batch_profile=True, max_batch_size=1,
    )
    return service, actor, client


def create_origin(lease):
    identity = {key: value for key, value in lease.items() if key != "capability"}
    scope = {"environment_id": "cpu-world", "scene_id": "cpu-scene", "episode_id": lease["episode_id"]}
    return identity, {
        "scope": scope,
        "lease_identity_sha256": digest(identity),
        "policy_session_id": lease["session_id"],
        "native_episode_id": lease["episode_id"],
        "native_scene_id": "cpu-scene",
        "server_epoch": lease["server_epoch"],
        "native_attempt_id": lease["attempt_id"],
        "assignment_generation": lease["generation"],
        "native_episode_index": lease["episode_index"],
        "physical_slot_id": lease["slot_id"],
        "official_task_id": lease["task"],
        "manifest_digest": lease["manifest_digest"],
    }


def fail_call(*args, **kwargs):
    raise AssertionError("lifecycle must use actual local registration and End")


def test_negotiated_install_native_end_and_retirement(monkeypatch):
    service, actor, client = policy_service(monkeypatch)
    try:
        owner = PolicyM3Owner(service, fail_call, CAPS)
        lease = client.register(registration(capabilities=CAPS), "cpu-owner")
        identity, origin = create_origin(lease)
        install = {"lease_identity": identity, "origin": origin, "capabilities": CAPS}
        with pytest.raises(ValueError, match="matching negotiated native lease"):
            owner.dispatch("install_policy_owner", {**install, "lease_identity": {**identity, "generation": 2}})
        assert owner.dispatch("install_policy_owner", install) == {"installed": True}
        with pytest.raises(ValueError, match="one negotiated Episode"):
            owner.dispatch("install_policy_owner", install)
        fake = {"artifact_id": "fake", "sha256": "a" * 64}
        with pytest.raises(ValueError, match="actual native End ACK"):
            owner.dispatch("retire_policy_owner", {"lease_identity": identity, "native_end_ref": fake})
        with pytest.raises(ValueError, match="unsupported native owner proof"):
            owner.dispatch("read_native_proof", {"kind": "EpisodeAdmission", "lookup": fake})
        with pytest.raises(ValueError, match="foreign native Ticket"):
            owner.dispatch("read_native_proof", {"kind": "NativeTicketBindingV1", "lookup": {
                "lease_identity_sha256": "c" * 64, "policy_session_id": lease["session_id"],
                "request_key": "a" * 64, "payload_sha256": "b" * 64,
            }})
        client.end()
        ack = client.last_end_ack
        end_ref = ack["native_end_ref"]
        assert actor.end(lease).body == json_bytes(ack)
        request = {"kind": "NativeEndV1", "lookup": end_ref}
        proof = owner.dispatch("read_native_proof", request)["proof"]
        assert proof == {
            "schema": "psm_m3_native_end_v1", "lease_identity_sha256": digest(identity),
            "policy_session_id": lease["session_id"], "native_episode_id": lease["episode_id"],
            "server_epoch": lease["server_epoch"], "L": 0, "quiescent": True,
            "local_cleared": True, "acknowledged": True,
        }
        assert digest(proof) == end_ref["sha256"]
        with pytest.raises(ValueError, match="awaits owner retirement"):
            actor.register(registration(generation=2), "cpu-owner")
        assert owner.dispatch("retire_policy_owner", {"lease_identity": identity, "native_end_ref": end_ref}) == {
            "retired": True,
        }
        with pytest.raises(ValueError, match="active native deployment"):
            owner.dispatch("read_native_proof", request)
        assert actor.read_m3_proof("NativeEndV1", end_ref) is None
        assert not actor.m3_capabilities
        assert actor.end(lease).body == json_bytes(ack)
    finally:
        assert actor.close()


def test_peer_abandonment_fences_bound_native_owner(monkeypatch):
    service, actor, client = policy_service(monkeypatch)
    try:
        owner = PolicyM3Owner(service, fail_call, CAPS)
        lease = client.register(registration(capabilities=CAPS), "cpu-owner")
        identity, origin = create_origin(lease)
        owner.dispatch("install_policy_owner", {"lease_identity": identity, "origin": origin, "capabilities": CAPS})
        owner.abandon()
        owner.abandon()
        assert not actor.m3_capabilities
        for read in (actor.result, actor.media_result):
            with pytest.raises(ValueError, match="no live Root authority"):
                read(lease, "a" * 64, "b" * 64)
        client.end()
        assert client.last_end_ack == {"acknowledged": True, **identity}
        assert actor.info()["sessions"] == 0
    finally:
        assert actor.close()


def test_v1_registration_and_end_bytes_are_unchanged(monkeypatch):
    service, actor, client = policy_service(monkeypatch)
    try:
        lease = client.register(registration(), "cpu-owner")
        identity, _ = create_origin(lease)
        assert client.registration_ack == {
            "lease": lease, "prediction_clock_domain": actor.clock_domain, "local_memory_mode": "required",
            "profile": actor.protocol, "capacity_profile": "legacy8",
        }
        client.end()
        assert actor.end(lease).body == json_bytes({"acknowledged": True, **identity})
    finally:
        assert actor.close()



def _serve_policy_process(bootstrap_fd, status_fd, stop_fd, scratch_root, mode):
    from contextlib import suppress
    from threading import Thread
    from base64 import b64decode
    from pathlib import Path
    from types import MethodType
    import os

    import torch

    from cosmos_framework.data.generator.action.utils.static_task_text import StaticTaskTextRecipe
    from cosmos_framework.inference.g2_native_policy import NativeG2Authority
    from cosmos_framework.inference.robocasa_composite_visual import prepare_robocasa_composite_frame
    from cosmos_framework.scripts.robocasa_transactions_b1_test import server
    from g2.language.initial_context import InitialLanguageRecipe
    from g2.online.spatial_provider import LiveSpatialProvider
    from g2.online.view_encoder import decode_rgb
    from g2.tests.test_online_spatial_provider import FixtureEncoder, _publish, _recipe

    with pytest.MonkeyPatch.context() as patch:
        service, _, _ = policy_service(patch)
        directory = Path(scratch_root)
        encoder = FixtureEncoder()
        encoder.close = lambda: None
        service.g2_conditions.provider = LiveSpatialProvider(directory, _recipe(), encoder, max_views=4)
        identity = _publish(directory / "g2-online-cpu-initial", frame=0).identity
        frame = prepare_robocasa_composite_frame(torch.zeros(3, 256, 512, dtype=torch.uint8), 256)
        native = service.g2_native_authority = SimpleNamespace(
            text_recipe=StaticTaskTextRecipe(
                17, 20, *frame.padded_single_frame.shape[-2:], service.g2_conditions.hooks.tokenizer_identity
            ),
            initial_language_recipe_id=InitialLanguageRecipe().recipe_id, state15_recipe_id=identity.state15_recipe_id,
            data_identity=identity.data_version, alignment_version=identity.alignment_version,
            validate_state=NativeG2Authority.validate_state, versions={},
        )
        native.validate_sample = MethodType(NativeG2Authority.validate_sample, native)
        service.model.vlm_processor = service.model
        service.local_memory_adapter.decode_image = lambda raw: torch.from_numpy(
            decode_rgb(b64decode(raw)).copy()
        ).permute(2, 0, 1)
        if mode == "abort":
            def before_provider(*args, **kwargs):
                raise ArithmeticError("CPU fault after admission, before Provider and Local")
            service.local_memory_adapter.prepare = before_provider
        service.cfg = SimpleNamespace(
            **vars(service.cfg), experiment_name="cpu", checkpoint_dir="cpu-fixture",
            http_400_on_error=True, action_stats_path=None,
        )
        service.setup_args = SimpleNamespace(config_file="cpu-fixture", config_file_type="yaml")
        service.raw_action_dim_source = "cpu"
        service.g2_native_authority.versions = {}
        patch.setattr(server, "ActionModelService", lambda args: service)
        patch.setattr(server, "get_local_ip", lambda: "127.0.0.1")
        original = server.ThreadingHTTPServer

        def bind_http(address, handler):
            httpd = original(address, handler)
            os.write(status_fd, json_bytes({
                "pid": os.getpid(), "port": httpd.server_port, "clock_domain": service.transactions.clock_domain,
            }))
            os.close(status_fd)

            def shutdown():
                try:
                    os.read(stop_fd, 1)
                finally:
                    os.close(stop_fd)
                with suppress(OSError):
                    httpd.shutdown()

            Thread(target=shutdown, daemon=True).start()
            return httpd

        patch.setattr(server, "ThreadingHTTPServer", bind_http)
        server.serve(SimpleNamespace(
            host="127.0.0.1", port=0, dump_dir=None, m3_owner_bootstrap_fd=bootstrap_fd,
        ))


@pytest.mark.parametrize("mode", ["success", "reject", "abort", "peer_lost"])
def test_two_process_native_ticket_reverse_readback_and_terminal(tmp_path, mode):
    from g2.language.initial_context import goal_language_recipe
    """Stock Policy and actual Root resolver across the agreed authenticated endpoints."""
    import os
    import secrets
    import select
    import subprocess
    import sys
    from dataclasses import asdict, replace
    from time import monotonic, sleep
    import hashlib
    import json

    import numpy as np
    import requests

    from cosmos_framework.inference.robocasa_session_transactions import strict_json
    from cosmos_framework.inference.robocasa_transaction_client import NativeSettlementError
    from cosmos_framework.scripts.g2_policy_server_test import g2_payload
    from cosmos_framework.scripts.robocasa_m3_native_test import NativeCase
    from cosmos_framework.simulation.robocasa.eval_v2_transactions import PolicyTransport

    bridge = pytest.importorskip("m3_owner_ipc")
    m3 = pytest.importorskip("policy_runtime.m3")
    root_owner = pytest.importorskip("agent_host.m3_owner")
    from g2.tests.test_online_spatial_provider import SOURCE, _publish, _recipe
    from policy_runtime.tests import test_m3_root as fixture

    roles = bridge.owner_socketpairs()
    root_out, root_in = roles["root"]
    policy_out, policy_in = roles["policy"]
    root_config, write_root = os.pipe()
    policy_config, write_policy = os.pipe()
    status_read, status_write = os.pipe()
    stop_read, stop_write = os.pipe()
    fds = [root_config, write_root, policy_config, write_policy, status_read, status_write, stop_read, stop_write]

    def close_fd(fd):
        if fd in fds:
            fds.remove(fd)
            os.close(fd)

    worker = endpoint = http = None
    seen = []
    selections = []
    try:
        worker = subprocess.Popen(
            [sys.executable, "-B", "-c",
             "from cosmos_framework.scripts.robocasa_m3_deployment_test import _serve_policy_process;"
             "import sys;_serve_policy_process(*map(int,sys.argv[1:4]),*sys.argv[4:])",
             str(policy_config), str(status_write), str(stop_read), str(tmp_path), mode],
            pass_fds=(policy_config, status_write, stop_read, policy_out.fileno(), policy_in.fileno()),
        )
        for fd in (policy_config, status_write, stop_read):
            close_fd(fd)
        binding_id = secrets.token_hex(16)
        for role, sockets, writer, peer_pid in (
            ("root", roles["root"], write_root, worker.pid),
            ("policy", roles["policy"], write_policy, os.getpid()),
        ):
            outgoing, incoming = sockets
            payload = bridge.bootstrap_record(
                role, outgoing.fileno(), incoming.fileno(), peer_pid=peer_pid, binding_id=binding_id,
            )
            os.write(writer, bridge.canonical(payload))
            close_fd(writer)
        # The Root bridge owns the original root descriptor numbers from its record.
        root_out.detach()
        root_in.detach()
        policy_out.close()
        policy_in.close()
        fds.remove(root_config)  # consumed by the common opener
        endpoint = bridge.open_owner_bridge(root_config, role="root")
        call_native = endpoint.call
        assert select.select([status_read], [], [], 15)[0], "stock CPU Policy startup"
        status = strict_json(os.read(status_read, 4096))
        close_fd(status_read)
        assert status["pid"] == worker.pid != os.getpid()
        base = f"http://127.0.0.1:{status['port']}"
        http = requests.Session()
        http.trust_env = False
        info = http.get(base + "/info", timeout=3).json()
        assert info["capabilities"] == CAPS
        client = TransactionPolicyClient(base, timeout_s=4, transport=http, batch_profile=True, max_batch_size=1)
        lease = client.register(registration(capabilities=CAPS), "cpu-owner")
        original, fixtures = fixture.authority_for(lease, native_scene=f"scene-{lease['episode_id']}")
        identity, _ = create_origin(lease)
        sources = {}

        def read(kind, lookup):
            if kind in (
                "NativeTicketBindingV1", "NativeSettlement", "ActualPolicyConditionV1",
                "ModelPublicationV1", "VerifiedPredictionContextV1",
            ):
                response = call_native(
                    "read_native_proof", {"kind": kind, "lookup": lookup},
                    deadline=bridge.request_deadline() or (monotonic() + 2),
                )
                seen.append((kind, response["proof"]))
                return response["proof"]
            return fixtures(kind, lookup)

        def spatial_input(publication):
            source = sources[publication["views_ref"]["artifact_id"]]
            assert source["sha256"] == publication["views_ref"]["sha256"]
            raw = (tmp_path / source["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == source["sha256"]
            return source, json.loads(raw)

        permit = m3.SequencePermit(
            origin=original.origin, budget=fixture.BUDGET, deadline=monotonic() + 24,
            clock_domain=status["clock_domain"], proof_reader=read,
        )
        permit.verify_origin(lease, client.protocol)
        permit.bind_host(fixture.CALLER[-1], CAPS)
        plan = permit.submit_sequence(fixture.sequence(permit), fixture.CALLER)["plan_ref"]
        text = "Navigate to the fridge."
        recipe = goal_language_recipe()
        run = fixture.activate(permit, fixtures, plan, 0, "cpu-run", stable_proof={
            "available_publication": {"S": 0},
            "role_binding_ref": permit.receipts.put("RoleBinding", {
                "native_scene_id": permit.origin["native_scene_id"],
                "task_set": {"binding_status": "BOUND", "entity_ids": ["entity_7"]},
            }),
            "selection_policy_ref": fixtures.publish("SelectionPolicy", {
                "top_variant": "without_robot", "recipe_id": _recipe()["recipe_id"], "max_views": 4,
            }),
            "text_recipe_ref": permit.receipts.put("GoalTextRecipe", recipe),
            "effective_text_ref": permit.receipts.put("EffectiveGoalText", {
                "schema": "g2_goal_language_record_v1", "spatial_frame": 0, "original_instruction": text,
                "augmented_instruction": text, "recipe": recipe,
            }),
            "original_instruction_sha256": hashlib.sha256(text.encode()).hexdigest(),
        })

        root = root_owner.RootOwner(permit, SimpleNamespace(
            spatial_input=spatial_input, provider_selection=lambda context, ref, body: selections.append((ref, body)),
        ))
        endpoint.start(root.dispatch)
        assert call_native("install_policy_owner", {
            "lease_identity": identity, "origin": permit.origin, "capabilities": CAPS,
        }, deadline=monotonic() + 3) == {"installed": True}

        transport = PolicyTransport(
            {"server_url": base, "predict_timeout_s": 4, "max_infer_batch_size": 1},
            client.registration_ack, monotonic() + 20, transport=http,
        )
        transport.local.begin(0)

        def post():
            F = permit.F
            pub = fixture.publication_at(permit, fixtures, F)
            resource = _publish(tmp_path / "g2-online-cpu-policy", frame=pub["S"], episode=lease["episode_id"])
            pub.update(source_sha256=SOURCE, views_ref={
                "artifact_id": resource.source["path"], "sha256": resource.source["sha256"],
            })
            sources[pub["views_ref"]["artifact_id"]] = resource.source
            fixtures.publish("PublicationAtS", pub, lower_ref=pub["views_ref"])
            native_identity = replace(
                resource.identity, decision_frame=F, logical_state_frame=pub["S"], subtask_id=run.scope["subtask_id"],
                task_binding_id=run.context["task_binding_id"],
            )
            g2 = {"identity": asdict(native_identity), "spatial_source": resource.source, "top_variant": pub["top_variant"]}
            context_ref = permit.context_for(
                run.id, permit.generation, observation=fixture.observation_at(permit, fixtures, F),
                publication=pub, prompt=text, condition_signature=m3.digest(g2),
            )
            record = g2_payload(lease, frame=F, subtask=run.scope["subtask_id"], scene=permit.origin["native_scene_id"])
            record["prompt"] = "altered text after the actual Root context was published" if mode == "reject" else text
            record["local_memory"] = transport.local.m3_payload(0, frontier=F)
            record["g2"] = {**g2, "static_text": {"kind": "m3_1_goal_context_ref_v1", **context_ref}}

            def observe(phase, event):
                args = event["request_key"], event["payload_sha256"]
                if phase == "request":
                    permit.authorize_dispatch(
                        context_ref, request_key=args[0], payload_sha256=args[1],
                        deadline=event["deadline"], frontier=event["frontier"], prediction=event["m3_prediction"],
                    )
                elif phase in ("admitted", "commit"):
                    permit.admit_dispatch(*args)
                    if phase == "commit":
                        transport.local.acknowledge(0, event["local_memory"])
                elif phase == "delivery_ack":
                    permit.settled(*args, disposition="acknowledged", local_frontier=F,
                                   publication_ref=event["model_publication_ref"])
                else:
                    assert phase in ("rejected", "aborted")
                    permit.rejected_dispatch(*args, event["settlement_ref"])

            control = SimpleNamespace(prediction_identity=lambda: permit.prediction_identity(context_ref))
            run_deadline = min(monotonic() + 6, run.reservation.deadline_ns / 1e9 - 0.001)
            with transport.m3_run(control), transport.controlled_run(deadline=run_deadline, observe=observe, on_retry=None):
                return transport.post(base + "/predict", json=record, timeout=4).json()

        if mode == "peer_lost":
            endpoint.close()
            end = monotonic() + 3
            while "capabilities" in http.get(base + "/info", timeout=1).json() and monotonic() < end:
                sleep(0.03)
            assert "capabilities" not in http.get(base + "/info", timeout=1).json()
            with pytest.raises(RuntimeError, match="no live Root authority"):
                post()
            client.end()
            assert client.last_end_ack == {"acknowledged": True, **identity}
            return
        if mode == "success":
            first = post()
            fixture.take(permit, run, 5)
            for i in range(5):
                transport.local.record_completed(
                    0, np.full((256, 512, 3), i + 1, dtype=np.uint8), [i / 64] * 15, source_step=i,
                )
            partial = post()
            assert partial["local_memory"]["encoded_steps"] == partial["local_memory"]["adapted_steps"] == 5
            assert transport.local.frontiers(0) == (5, 5)
            case = SimpleNamespace(permit=permit, plan=plan, run=run, fixture=fixture, wire=partial)
            NativeCase.replan(case, "same-f-cpu")
            again = post()
            assert again["m3_prediction"]["predecessor_key"] == partial["request_key"] != first["request_key"]
            assert again["local_memory"]["committed_read_only"] and again["local_memory"]["encoded_steps"] == 0
            publication = read("ModelPublicationV1", partial["model_publication_ref"])
            assert publication["history_source_steps"] == list(range(5))
            assert publication["L_before"] == 0 and publication["L_after"] == 5
            selection = permit.receipts.get("ProviderSelectionV1", publication["provider_selection_ref"])
            ordered = permit.receipts.get("OrderedViews", selection["ordered_views_ref"])
            assert [row["request_variant"] for row in ordered["views"]] == [None, "without_robot"]
            assert len(selections) == 3
        else:
            with pytest.raises(NativeSettlementError) as fault:
                post()
            assert fault.value.verified
            settlement = [proof for kind, proof in seen if kind == "NativeSettlement"][-1]
            assert settlement["F"] == settlement["L"] == 0 and not selections
            if mode == "abort":
                original_context = read("VerifiedPredictionContextV1", settlement["verified_context_ref"])
                assert settlement["admitted"] is True and settlement["disposition"] == "aborted"
                assert original_context["ticket"]["request_key"] == settlement["request_key"]
                assert original_context["ticket"]["payload_sha256"] == settlement["payload_sha256"]
                assert settlement["m3_prediction"]["prediction_generation"] == 1
                assert m3.digest(original_context) == settlement["verified_context_ref"]["sha256"]
                assert read("VerifiedPredictionContextV1", {
                    **settlement["verified_context_ref"], "sha256": "a" * 64,
                }) is None
            else:
                assert settlement["admitted"] is False and settlement["disposition"] == "rejected"
                assert not {"verified_context_ref", "permit_generation", "m3_prediction"}.intersection(settlement)
            assert not any(kind == "ModelPublicationV1" for kind, _ in seen)
        assert any(kind == "NativeTicketBindingV1" and proof is not None for kind, proof in seen)
        client.end()
        ref = client.last_end_ack["native_end_ref"]
        end = call_native("read_native_proof", {"kind": "NativeEndV1", "lookup": ref}, deadline=monotonic() + 2)["proof"]
        assert end["L"] == (5 if mode == "success" else 0) and end["local_cleared"] and end["quiescent"]
        assert call_native("retire_policy_owner", {"lease_identity": identity, "native_end_ref": ref},
                           deadline=monotonic() + 2) == {"retired": True}
    finally:
        if http is not None:
            http.close()
        if endpoint is not None:
            endpoint.close()
        for outgoing, incoming in roles.values():
            outgoing.close()
            incoming.close()
        for fd in tuple(fds):
            close_fd(fd)
        if worker is not None:
            try:
                worker.wait(timeout=9)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait(timeout=4)
            assert worker.returncode == 0
