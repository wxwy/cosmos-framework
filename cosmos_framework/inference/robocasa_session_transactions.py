"""Opt-in B=1 inference actor with owned Sessions and replay-aware admission.

One executor serializes model-owned encode/scan/generation. HTTP threads only
validate/queue/cancel; only executor quiescence permits resource release or End
ACK. This module does not create simulators or enable native batching.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import secrets
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from cosmos_framework.inference.local_memory_state import CachedMemoryResponse
from cosmos_framework.inference.robocasa_m3_prediction import (
    GOALS,
    PREDICTIONS,
    ModelContext,
    capabilities,
    goal_locator,
    policy_context,
    prediction_identity,
    prediction_wire,
)

PROTOCOL = "robocasa.session-transactions.b1.v1"
MAX_M3_RECEIPTS = 8192
NO_TTT_PROTOCOL = "robocasa.session-transactions.no-ttt.v1"
MAX_BODY = 32 * 1024**2
MAX_RESPONSE = 1024**2


def transaction_capacity(profile):
    if profile not in ("legacy8", "streaming32"):
        raise ValueError("explicit transaction capacity profile required")
    return 32 if profile == "streaming32" else 8


def protocol_for_mode(mode):
    if mode not in ("off", "required"):
        raise ValueError("explicit off|required Local-TTT mode required")
    return PROTOCOL if mode == "required" else NO_TTT_PROTOCOL


def request_frontier(payload, mode):
    """No-TTT has a transaction sequence, never a fabricated Local frontier."""
    if mode == "required":
        local = payload.get("local_memory")
        if not isinstance(local, dict):
            raise ValueError("Local evidence object required")
        value = local.get("consumer_step")
    else:
        inference = payload.get("inference")
        if not isinstance(inference, dict) or set(inference) != {"session_id", "episode_id", "request_index"}:
            raise ValueError("exact No-TTT inference identity required")
        value = inference["request_index"]
    if type(value) is not int or value < 0 or (mode == "off" and value > 100000):
        raise ValueError("bounded integer inference frontier required")
    return value


@dataclass(frozen=True)
class _CommittedResponse:
    frontier: int
    response: CachedMemoryResponse


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def strict_json(raw: bytes) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    def invalid(_):
        raise ValueError("non-finite JSON constant")

    value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError("JSON object required")
    return value


def identifier(value: Any, *, limit=128) -> str:
    if not isinstance(value, str) or not value or len(value) > limit or any(ord(c) < 32 for c in value):
        raise ValueError("nonempty bounded identifier required")
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def monotonic_clock_domain() -> str:
    """Prove Linux same-boot/same-monotonic-offset comparability, including containers.

    Arbitrary remote monotonic clocks are unsupported. Missing kernel evidence is
    an error, never a wall-clock or receive-time budget fallback.
    """
    info = time.get_clock_info("monotonic")
    if sys.platform != "linux" or not info.monotonic or info.implementation != "clock_gettime(CLOCK_MONOTONIC)":
        raise ValueError("proven Linux CLOCK_MONOTONIC domain required")

    def read(path):
        with Path(path).open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError("bounded kernel clock identity required")
        return raw.decode("ascii")

    boot = str(uuid.UUID(read("/proc/sys/kernel/random/boot_id").strip()))
    rows = [line.split() for line in read("/proc/self/timens_offsets").splitlines()]
    offsets = [row for row in rows if row and row[0] == "monotonic"]
    if len(offsets) != 1 or len(offsets[0]) != 3:
        raise ValueError("kernel monotonic namespace offset required")
    seconds, nanos = map(int, offsets[0][1:])
    if not 0 <= nanos < 10**9:
        raise ValueError("invalid kernel monotonic offset")
    return digest({"clock": "linux.CLOCK_MONOTONIC", "boot_id": boot, "offset_ns": seconds * 10**9 + nanos})


def original_deadline(budget: dict, domain: str, now: float, timeout_s: float) -> float:
    if not isinstance(budget, dict) or set(budget) != {"clock_domain", "started_at", "deadline"}:
        raise ValueError("exact original prediction budget required")
    if budget["clock_domain"] != domain:
        raise ValueError("prediction clock domain mismatch")
    start, end = budget["started_at"], budget["deadline"]
    if any(
        type(value) not in (int, float) or abs(value) > 10**15 or not math.isfinite(value) for value in (start, end)
    ):
        raise ValueError("finite original prediction budget required")
    if start < 0 or start > now or end <= start or end > start + timeout_s:
        raise ValueError("invalid original prediction budget or exceeds Server cap")
    if end <= now:
        raise TimeoutError("original prediction deadline exhausted before admission")
    return end


@dataclass(frozen=True)
class SessionLease:
    server_epoch: str
    run_lease: str
    manifest_digest: str
    slot_id: str
    generation: int
    task: str
    episode_index: int
    attempt_id: str
    session_id: str
    episode_id: str
    capability: str

    def identity(self) -> dict:
        return {key: value for key, value in asdict(self).items() if key != "capability"}


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes

    def json(self) -> dict:
        return strict_json(self.body)


@dataclass(eq=False)
class _Ticket:
    key: str
    payload_sha256: str
    lease: SessionLease
    payload: dict
    size: int
    deadline: float
    enqueued_at: float = 0.0
    state: str = "QUEUED"
    cancelled: bool = False
    quiescent: bool = False
    update: Any = None
    m3_budget: bytes | None = None
    m3_prediction: dict | None = None
    m3_context: ModelContext | None = None
    m3_frontier: int = 0
    m3_local_before: int = 0
    m3_publication: dict | None = None
    m3_admission_ref: dict | None = None
    m3_local_entered: bool = False
    m3_commit_entered: bool = False
    m3_settlement: str | None = None
    m3_failure: Reply | None = None


class SessionTransactions:
    def __init__(
        self,
        adapter,
        generate: Callable[[dict, Any], list],
        quiesce: Callable[[], None],
        *,
        owner_token: str,
        run_lease: str,
        manifest_digest: str,
        slot_ids: tuple[str, ...],
        model_lock=None,
        timeout_s=600.0,
        max_bytes=128 * 1024**2,
        clock=time.monotonic,
        capacity_profile="legacy8",
        conditions=None,
    ):
        self.mode = adapter.mode
        self.protocol = protocol_for_mode(self.mode)
        if (adapter.memory is not None) != (self.mode == "required"):
            raise ValueError("transaction mode must match actual Local-TTT capability")
        self.capacity_profile = capacity_profile
        capacity = transaction_capacity(capacity_profile)
        if not 1 <= len(slot_ids) <= capacity or len(set(slot_ids)) != len(slot_ids):
            raise ValueError(f"one to {capacity} distinct bounded physical Slot identities required")
        if not math.isfinite(timeout_s) or timeout_s <= 0 or type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("positive finite transaction bounds required")
        if len(manifest_digest) != 64 or any(c not in "0123456789abcdef" for c in manifest_digest):
            raise ValueError("manifest SHA256 required")
        self.adapter, self.generate, self.quiesce = adapter, generate, quiesce
        self.conditions = conditions
        self.owner_token = identifier(owner_token, limit=256)
        self.run_lease, self.manifest_digest = identifier(run_lease), manifest_digest
        self.slot_ids = tuple(identifier(slot, limit=64) for slot in slot_ids)
        self.timeout_s, self.max_bytes, self.clock = timeout_s, max_bytes, clock
        self.clock_domain = monotonic_clock_domain()
        self.server_epoch = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._model_lock = model_lock if model_lock is not None else threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-ttt-b1")
        self._leases: dict[str, SessionLease] = {}
        self._closed: dict[str, SessionLease] = {}
        self._generations = dict.fromkeys(self.slot_ids, 0)
        self._closing: dict[str, str] = {}
        self._failed: dict[str, dict] = {}
        self._tickets: dict[str, _Ticket] = {}
        self._responses: dict[str, _CommittedResponse] = {}
        self._busy = False
        self._quarantined = False
        self._stopping = False
        self.m3_capabilities = frozenset()
        self._m3_authority = None
        self._m3_verify_text = None
        self._m3_leases = {}
        self._m3_last = {}
        self._m3_rejected = {}
        self._m3_receipts = {}
        self._m3_deployment_session = None
        self._m3_owner_lost = False
        self._m3_end = None
        self.http_slots = threading.BoundedSemaphore(len(self.slot_ids) + 1)

    def enable_m3(self, supported=(GOALS, PREDICTIONS)):
        """Owner provisioning before registration, when the native lease does not exist yet."""
        selected = capabilities(supported)
        with self._lock:
            if (
                not selected
                or self._leases
                or any(self._generations.values())
                or self.m3_capabilities
                or self.mode != "required"
                or getattr(self.adapter, "feature_evidence_owner", None) is not None
                or self.adapter.memory.action_horizon != 16
                or getattr(self.conditions, "profile", None) != "g2_r2"
            ):
                raise ValueError("M3 requires pre-registration R2 server_vae H16/K16 configuration")
            self.m3_capabilities = selected
        return selected

    def install_m3(self, authority, proof, *, verify_text):
        """Bind the deployment's trusted Root owner to the actual negotiated lease."""
        with self._lock:
            lease = self._lease(proof)
            self._usable(lease)
            origin = authority.origin
            if (
                not self._m3_leases.get(lease.session_id)
                or self._m3_authority is not None
                or authority.domain != self.clock_domain
                or origin["lease_identity_sha256"] != digest(lease.identity())
                or origin["policy_session_id"] != lease.session_id
                or origin["server_epoch"] != lease.server_epoch
                or origin["native_episode_id"] != lease.episode_id
                or not any(callable(getattr(authority, method, None)) for method in ("dispatch_ref", "verify_goal"))
                or not callable(verify_text)
            ):
                raise ValueError("M3 authority differs from the negotiated native Episode")
            provider = self.conditions.provider
            if not callable(getattr(provider, "selection_for", None)):
                raise ValueError("M3 requires real Provider selection readback")
            provider.install_m3(authority)
            self._m3_authority = authority
            self._m3_verify_text = verify_text

    def install_deployment_m3(self, authority, identity, selected, *, verify_text):
        """Resolve the private install against the actual registered lease."""
        with self._lock:
            lease = self._leases.get(identity["slot_id"])
            origin = authority.origin
            fields = {
                "native_attempt_id": "attempt_id", "assignment_generation": "generation", "manifest_digest": "manifest_digest",
                "physical_slot_id": "slot_id", "native_episode_index": "episode_index", "official_task_id": "task",
            }
            if (
                lease is None
                or type(identity["generation"]) is not int
                or type(identity["episode_index"]) is not int
                or lease.identity() != identity
                or self._m3_owner_lost
                or self._m3_leases.get(lease.session_id) != selected
                or any(origin.get(field) != identity[key] for field, key in fields.items())
            ):
                raise ValueError("private owner install lacks the matching negotiated native lease")
            self.install_m3(authority, asdict(lease), verify_text=verify_text)
            self._m3_deployment_session = lease.session_id

    def retire_deployment_m3(self, identity, end_ref):
        with self._lock:
            lease = self._closed.get(identity["slot_id"])
            if (
                lease is None or lease.identity() != identity
                or self._m3_end != (lease.session_id, end_ref)
                or self._m3_deployment_session != lease.session_id
            ):
                raise ValueError("managed Policy retirement requires the actual native End ACK")
            self._disable_m3_owner()

    def abandon_deployment_m3(self, identity=None):
        """A dead owner cannot leave a new managed request or publication enabled."""
        with self._lock:
            if identity is not None and identity["session_id"] != self._m3_deployment_session:
                raise ValueError("foreign lost native owner")
            self._disable_m3_owner()
            for ticket in self._tickets.values():
                if ticket.m3_budget is not None:
                    ticket.cancelled = True
            self._changed.notify_all()

    def _disable_m3_owner(self):
        self._m3_owner_lost = True
        self.m3_capabilities = frozenset()
        self._m3_authority = None
        self._m3_verify_text = None
        self._m3_receipts.clear()

    def _native_ticket(self, ticket):
        return {
            "lease_identity_sha256": digest(ticket.lease.identity()),
            "policy_session_id": ticket.lease.session_id,
            "server_epoch": ticket.lease.server_epoch,
            "F": ticket.m3_frontier,
            "request_key": ticket.key,
            "payload_sha256": ticket.payload_sha256,
            "deadline": {"clock_id": self.clock_domain, "monotonic_ns": str(int(ticket.deadline * 10**9))},
        }

    def read_m3_proof(self, kind, lookup):
        """Trusted owner readback. There is no client endpoint for this store."""
        with self._lock:
            if self._m3_owner_lost:
                return None
            if kind == "NativeTicketBindingV1" and type(lookup) is dict:
                ticket = self._tickets.get(lookup.get("request_key"))
                if (
                    ticket is None or ticket.m3_budget is None or ticket.cancelled
                    or ticket.lease.slot_id in self._closing or self.clock() >= ticket.deadline
                ):
                    return None
                body = self._native_ticket(ticket)
                fields = ("lease_identity_sha256", "policy_session_id", "request_key", "payload_sha256")
                return body if lookup == {k: body[k] for k in fields} else None
            if type(lookup) is not dict or set(lookup) != {"artifact_id", "sha256"}:
                return None
            receipt = self._m3_receipts.get(lookup["artifact_id"])
            if receipt is None or receipt[0] != kind or hashlib.sha256(receipt[1]).hexdigest() != lookup["sha256"]:
                return None
            return strict_json(receipt[1])

    def _m3_ref(self, kind, body):
        raw = json_bytes(body)
        pin = hashlib.sha256(raw).hexdigest()
        return {"artifact_id": f"native/{self.server_epoch}/{kind}/{pin}", "sha256": pin}, (kind, raw)

    def _resolve_m3(self, ticket, locator):
        # The native and Root short locks are both free during remote verification.
        authority, verify_text = self._m3_authority, self._m3_verify_text
        if authority is None or verify_text is None:
            raise ValueError("managed native lease has no live Root authority")
        native = self._native_ticket(ticket)
        identity_record = ticket.payload["g2"]["identity"]
        verify = getattr(authority, "verify_goal", None)
        text_input = None
        if verify is not None:
            result = verify(locator, native, identity_record, deadline=ticket.deadline)
            verified = result["verified_context"]
            text_input = result["effective_text"], result["goal_text_recipe"], result["activation_S"]
        else:
            from policy_runtime.m3 import resolve_goal_context

            dispatch = authority.dispatch_ref(ticket.key, ticket.payload_sha256)
            verified = resolve_goal_context(
                locator, native_ticket=native, g2_identity=identity_record,
                admitted_dispatch=dispatch, authority=authority,
            )
        prediction = ticket.m3_prediction
        if prediction is not None and (
            prediction["run_id"] != verified["scope"]["run_id"]
            or prediction["revision"] != verified["scope"]["revision"]
            or prediction["permit_generation"] != verified["permit_generation"]
            or prediction["activation_id"] != verified["stable_goal_binding"]["activation_id"]
        ):
            raise ValueError("prediction generation belongs to a foreign active goal")
        identity = self.conditions.validate_request(ticket.payload, verified_context=verified)
        text = verify_text(verified, authority, identity, text_input=text_input)
        return ModelContext(verified, authority, ticket.m3_local_before, text)

    def _prepare_local(self, ticket):
        if ticket.m3_context is None:
            return self.adapter.prepare(ticket.payload)
        # Recheck the same actual Ticket on the executor before any Local work.
        current = self._resolve_m3(ticket, goal_locator(ticket.payload))
        if current.verified != ticket.m3_context.verified or current.task_text != ticket.m3_context.task_text:
            raise ValueError("native verified goal changed before Local preparation")
        with self._lock:
            self._fence(ticket)
            ticket.m3_local_entered = True
        return self.adapter.prepare(ticket.payload, m3_local_frontier=ticket.m3_local_before)

    def _m3_failure_reply(self, ticket, *, admitted):
        if self._m3_owner_lost or len(self._m3_receipts) >= MAX_M3_RECEIPTS:
            return None
        disposition = "aborted" if admitted else "rejected"
        proof = {
            "request_key": ticket.key,
            "payload_sha256": ticket.payload_sha256,
            "L": ticket.m3_local_before,
            "quiescent": True,
            "admitted": admitted,
            "disposition": disposition,
            "F": ticket.m3_frontier,
        }
        if admitted:
            if ticket.m3_admission_ref is None:
                raise RuntimeError("admitted M3 abort lacks native verified context")
            proof["verified_context_ref"] = ticket.m3_admission_ref
            proof["permit_generation"] = ticket.m3_context.verified["permit_generation"]
            if ticket.m3_prediction is not None:
                proof["m3_prediction"] = ticket.m3_prediction
        ref, row = self._m3_ref("NativeSettlement", proof)
        self._m3_receipts[ref["artifact_id"]] = row
        return self._reply(409, {**proof, "state": disposition.upper(), "settlement_ref": ref})

    def _settle_m3_abort(self, ticket):
        # A failed history encode/scan or attempted publication is unresolved.
        # A side-effect-free read/lazy attempt may settle after real quiescence.
        if (
            ticket.m3_budget is None
            or ticket.lease.slot_id in self._closing
            or self.clock() >= ticket.deadline
            or ticket.m3_commit_entered
            or ticket.m3_admission_ref is None
            or (ticket.m3_local_entered and ticket.m3_local_before != ticket.m3_frontier)
        ):
            return
        reply = self._m3_failure_reply(ticket, admitted=True)
        if reply is not None:
            ticket.m3_failure = reply
            ticket.m3_settlement = "aborted"
            self._failed.pop(ticket.lease.slot_id, None)

    def _reply(self, status, value):
        return Reply(status, json_bytes(value))

    def info(self) -> dict:
        with self._lock:
            return {
                "enabled": True,
                "profile": self.protocol,
                "local_memory_mode": self.mode,
                "server_epoch": self.server_epoch,
                "run_lease": self.run_lease,
                "manifest_digest": self.manifest_digest,
                "slot_ids": list(self.slot_ids),
                "max_native_batch": 1,
                "capacity_profile": self.capacity_profile,
                "sessions": len(self._leases),
                "tickets": len(self._tickets),
                "encoded_bytes": sum(ticket.size for ticket in self._tickets.values()),
                "busy": self._busy,
                "quarantined": self._quarantined,
                "stopping": self._stopping,
                "generated_media": "unsupported_in_b1_increment",
                "timeout_s": self.timeout_s,
                "prediction_clock_domain": self.clock_domain,
                "max_encoded_bytes": self.max_bytes,
                "max_item_bytes": MAX_BODY,
                "max_http_requests": len(self.slot_ids) + 1,
            }

    def _healthy(self):
        if self._quarantined or self._stopping:
            raise RuntimeError("transaction actor unavailable; owned Server recovery required")

    def _registration_reply(self, lease):
        return self._reply(
            200,
            {
                "lease": asdict(lease),
                "prediction_clock_domain": self.clock_domain,
                "local_memory_mode": self.mode,
                "profile": self.protocol,
                "capacity_profile": self.capacity_profile,
                **({"capabilities": sorted(self._m3_leases[lease.session_id])}
                   if self._m3_leases.get(lease.session_id) else {}),
            },
        )

    def register(self, record: dict, owner_token: str) -> Reply:
        if not secrets.compare_digest(owner_token, self.owner_token):
            raise ValueError("registration requires coordinator capability")
        if "capabilities" in record and type(record["capabilities"]) is not list:
            raise ValueError("registration capabilities must be a wire array")
        agreed = capabilities(record.get("capabilities", ()))
        record = {k: v for k, v in record.items() if k != "capabilities"}
        if set(record) != {
            "run_lease",
            "manifest_digest",
            "slot_id",
            "generation",
            "task",
            "episode_index",
            "attempt_id",
        }:
            raise ValueError("exact registration identity required")
        if (record["run_lease"], record["manifest_digest"]) != (self.run_lease, self.manifest_digest):
            raise ValueError("foreign run/manifest registration")
        slot = record["slot_id"]
        if slot not in self.slot_ids or type(record["generation"]) is not int or not 1 <= record["generation"] < 2**63:
            raise ValueError("invalid physical Slot/generation")
        if type(record["episode_index"]) is not int or record["episode_index"] < 0:
            raise ValueError("invalid logical Episode")
        identifier(record["task"])
        identifier(record["attempt_id"])
        with self._lock:
            self._healthy()
            if not agreed <= self.m3_capabilities:
                raise ValueError("native registration capability not available")
            current = self._leases.get(slot)
            if current is not None:
                expected = {key: getattr(current, key) for key in record}
                if record == expected and agreed == self._m3_leases.get(current.session_id, frozenset()):
                    return self._registration_reply(current)
                raise ValueError("previous physical Slot assignment has not received End ACK")
            ended = self._closed.get(slot)
            if ended is not None and ended.session_id == self._m3_deployment_session and not self._m3_owner_lost:
                raise ValueError("native managed slot awaits owner retirement")
            if agreed and (self._m3_leases or self._m3_authority is not None):
                raise ValueError("Provider already belongs to a managed native Episode")
            if record["generation"] <= self._generations[slot]:
                raise ValueError("stale Slot generation")
            unique = f"{self.server_epoch}:{slot}:{record['generation']}:{uuid.uuid4().hex}"
            lease = SessionLease(
                self.server_epoch,
                **record,
                session_id=unique,
                episode_id=uuid.uuid4().hex,
                capability=secrets.token_urlsafe(32),
            )
            self._generations[slot] = lease.generation
            self._leases[slot] = lease
            if agreed:
                self._m3_leases[lease.session_id] = agreed
            self._failed.pop(slot, None)
            return self._registration_reply(lease)

    def _lease(self, proof: dict, *, closed=False) -> SessionLease:
        if not isinstance(proof, dict) or set(proof) != set(SessionLease.__dataclass_fields__):
            raise ValueError("exact assignment proof required")
        lease = self._leases.get(proof["slot_id"])
        if lease is None and closed:
            lease = self._closed.get(proof["slot_id"])
        if (
            lease is None
            or type(proof["generation"]) is not int
            or type(proof["episode_index"]) is not int
            or not isinstance(proof["capability"], str)
            or not secrets.compare_digest(proof["capability"], lease.capability)
            or {k: v for k, v in proof.items() if k != "capability"} != lease.identity()
        ):
            raise ValueError("stale or foreign assignment")
        return lease

    def _require_m3_owner(self, lease):
        if self._m3_owner_lost and (
            lease.session_id == self._m3_deployment_session or lease.session_id in self._m3_leases
        ):
            raise ValueError("managed native lease has no live Root authority")

    def _usable(self, lease):
        self._healthy()
        self._require_m3_owner(lease)
        if lease.slot_id in self._closing or lease.slot_id in self._failed:
            raise RuntimeError("Episode closing/failed; explicit End and a new Attempt required")

    def _expire(self, ticket):
        if self.clock() >= ticket.deadline:
            ticket.cancelled = True
        if ticket.cancelled:
            raise RuntimeError("inference cancelled/expired; cleanup is not yet proven")

    def _release(self, ticket):
        if not ticket.quiescent or ticket.state not in ("COMMITTED", "ABORTED"):
            raise RuntimeError("cannot release unquiesced inference ownership")
        if self._tickets.get(ticket.key) is ticket:
            del self._tickets[ticket.key]
            ticket.payload, ticket.update = {}, None
            self._changed.notify_all()

    def submit(self, proof: dict, payload: dict, *, budget: dict) -> Reply:
        deadline = original_deadline(budget, self.clock_domain, self.clock(), self.timeout_s)
        raw = json_bytes(payload)
        if len(raw) > MAX_BODY:
            raise ValueError("encoded inference item exceeds bound")
        payload = strict_json(raw)  # Freeze caller-owned structures before admission.
        if not self._payload_keys_valid(payload):
            raise ValueError("B1 policy payload requires observation/state/local evidence; media must be off")
        frontier = request_frontier(payload, self.mode)
        local = payload["local_memory"] if self.mode == "required" else payload["inference"]
        if self.mode == "required" and (not isinstance(local.get("evidence"), list) or len(local["evidence"]) > 16):
            raise ValueError("completed evidence must be bounded by H16")
        payload_sha = hashlib.sha256(raw).hexdigest()
        with self._lock:
            lease = self._lease(proof)
            if (local.get("session_id"), local.get("episode_id")) != (lease.session_id, lease.episode_id):
                raise ValueError("Local evidence belongs to another assignment")
            selected = self._m3_leases.get(lease.session_id, frozenset())
            locator = goal_locator(payload)
            prediction = prediction_identity(payload["m3_prediction"]) if "m3_prediction" in payload else None
            if bool(selected) != (locator is not None) or (PREDICTIONS in selected) != (prediction is not None):
                raise ValueError("request differs from negotiated native M3 capability")
            if locator is not None:
                ticket, replay = self._reserve_m3_ticket(
                    lease, payload, raw, payload_sha, budget, deadline, frontier, prediction
                )
            else:
                return self._submit_v1(lease, payload, raw, payload_sha, budget, deadline, frontier, local)
        if replay is not None:
            return replay
        return self._admit_m3_ticket(ticket, locator)

    def _submit_v1(self, lease, payload, raw, payload_sha, budget, deadline, frontier, local):
        key = digest({"protocol": self.protocol, **lease.identity(), "frontier": frontier})
        previous = self._responses.get(lease.session_id)
        cached = previous.response if previous else None
        if cached is not None and cached.request_key == key and cached.payload_sha256 != payload_sha:
            raise ValueError("request identity reused with changed payload")
        ticket = self._tickets.get(key)
        if ticket is not None:
            if ticket.lease != lease or ticket.payload_sha256 != payload_sha:
                raise ValueError("inflight request identity reused with changed payload")
            return self._result(lease, key, payload_sha)
        self._usable(lease)
        if cached is not None and cached.request_key == key:
            return Reply(200, cached.body)  # Post-ACK replay never creates a new Ticket.
        if previous is not None and frontier <= previous.frontier:
            raise ValueError("stale or evicted evidence frontier")
        if previous is None:
            if frontier != 0 or (self.mode == "required" and local["evidence"]):
                raise ValueError("fresh Episode must start at frontier0 without evidence")
        elif frontier - previous.frontier != (len(local["evidence"]) if self.mode == "required" else 1):
            raise ValueError("bounded contiguous completed evidence required")
        if any(item.lease.slot_id == lease.slot_id for item in self._tickets.values()):
            raise ValueError("one queued/inflight/undelivered request per physical Slot")
        if sum(item.size for item in self._tickets.values()) + len(raw) > self.max_bytes:
            raise RuntimeError("bounded encoded-request capacity exhausted")
        # Include body validation/serialization/lock wait in the SAME original budget.
        original_deadline(budget, self.clock_domain, self.clock(), self.timeout_s)
        ticket = _Ticket(key, payload_sha, lease, payload, len(raw), deadline, self.clock())
        self._tickets[key] = ticket
        try:
            self._schedule(ticket)
        except BaseException:
            del self._tickets[key]
            raise
        return self._pending(ticket)

    @staticmethod
    def _check_m3_successor(last, frontier, prediction):
        if last is not None and last.m3_settlement not in ("acknowledged", "aborted"):
            raise ValueError("previous native generation is not proven settled")
        if prediction is None:
            return
        if (
            prediction["prediction_generation"]
            != (1 if last is None else last.m3_prediction["prediction_generation"] + 1)
            or prediction["predecessor_key"] != (None if last is None else last.key)
            or (last is not None and frontier < last.m3_frontier)
        ):
            raise ValueError("invalid native M3 generation, predecessor or frontier")

    def _reserve_m3_ticket(self, lease, payload, raw, payload_sha, budget, deadline, frontier, prediction):
        session = lease.session_id
        if self._m3_authority is None or self._m3_owner_lost:
            raise ValueError("managed native lease has no live Root authority")
        key = digest(prediction_wire(self.protocol, lease.identity(), frontier, prediction))
        frozen_budget = json_bytes(budget)
        last = self._m3_last.get(session)
        existing = self._tickets.get(key)
        if existing is None and last is not None and last.key == key:
            existing = last
        rejected = self._m3_rejected.get(session)
        if existing is None and rejected is not None and rejected.key == key:
            existing = rejected
        if existing is not None:
            if existing.lease != lease or existing.payload_sha256 != payload_sha or existing.m3_budget != frozen_budget:
                raise ValueError("M3 retry changed payload or original budget")
            return None, self._result(lease, key, payload_sha)
        self._usable(lease)
        self._check_m3_successor(last, frontier, prediction)
        previous = self._responses.get(session)
        L = previous.frontier if previous is not None else 0
        if prediction is None and previous is not None and frontier <= L:
            raise ValueError("M3.1 retains the native v1 frontier rule")
        rows = payload["local_memory"]["evidence"]
        if (
            (last is None and frontier != 0)
            or (last is not None and frontier < last.m3_frontier)
            or not 0 <= L <= frontier <= L + 16
            or payload["local_memory"].get("reset") is not False
            or len(rows) != frontier - L
            or any(type(row) is not dict or type(row.get("source_step")) is not int or row["source_step"] != i
                   for i, row in enumerate(rows, L))
        ):
            raise ValueError("M3 requires real contiguous Local history [L,F) without a reset")
        if any(t.lease.slot_id == lease.slot_id for t in self._tickets.values()):
            raise ValueError("one queued/inflight/undelivered M3 Ticket per physical Slot")
        if sum(t.size for t in self._tickets.values()) + len(raw) > self.max_bytes:
            raise RuntimeError("bounded encoded-request capacity exhausted")
        if len(self._m3_receipts) > MAX_M3_RECEIPTS - 3:
            raise RuntimeError("bounded native M3 receipt capacity exhausted")
        ticket = _Ticket(
            key, payload_sha, lease, payload, len(raw), deadline, self.clock(),
            state="ADMITTING", m3_budget=frozen_budget, m3_prediction=prediction,
            m3_frontier=frontier, m3_local_before=L,
        )
        self._tickets[ticket.key] = ticket
        return ticket, None

    def _admit_m3_ticket(self, ticket, locator):
        try:
            context = self._resolve_m3(ticket, locator)
            context_ref, context_record = self._m3_ref("VerifiedPredictionContextV1", context.verified)
            with self._lock:
                self._fence(ticket)
                ticket.m3_context = context
                ticket.state = "QUEUED"
                reply = self._pending(ticket)
                session = ticket.lease.session_id
                previous = self._m3_last.get(session)
                proofs = {**self._m3_receipts, context_ref["artifact_id"]: context_record}
                ticket.m3_admission_ref = context_ref
                self._m3_last[session] = ticket
                try:
                    self._schedule(ticket)
                except BaseException:
                    ticket.m3_admission_ref = None
                    if previous is None:
                        self._m3_last.pop(session)
                    else:
                        self._m3_last[session] = previous
                    raise
                self._m3_receipts = proofs
            return reply
        except BaseException as error:
            with self._lock:
                ticket.quiescent = True
                ticket.m3_context = None
                ticket.state = "ABORTED"
                self._release(ticket)
                reply = None
                if isinstance(error, Exception) and not ticket.cancelled and self.clock() < ticket.deadline:
                    reply = self._m3_failure_reply(ticket, admitted=False)
                    ticket.m3_failure = reply
                    self._m3_rejected[ticket.lease.session_id] = ticket
                elif ticket.lease.slot_id not in self._closing:
                    self._failed[ticket.lease.slot_id] = {
                        "request_key": ticket.key, "payload_sha256": ticket.payload_sha256,
                        "state": "ABORTED", "quiescent": True,
                    }
                self._complete_end_cleanups()
            if reply is not None:
                return reply
            raise

    def _m3_publication_fields(self, ticket):
        context = ticket.m3_context
        if context is None:
            return {}
        if context.condition is None or context.publication is None:
            raise ValueError("native model did not produce verified goal consumption evidence")
        cond_ref, cond_record = self._m3_ref("ActualPolicyConditionV1", context.condition)
        pub_ref, pub_record = self._m3_ref(
            "ModelPublicationV1", {**context.publication, "actual_condition_ref": cond_ref}
        )
        ticket.m3_publication = {cond_ref["artifact_id"]: cond_record, pub_ref["artifact_id"]: pub_record}
        return {
            "model_publication_ref": pub_ref,
            **({"m3_prediction": ticket.m3_prediction} if ticket.m3_prediction is not None else {}),
        }

    def _payload_keys_valid(self, payload):
        state_key = "local_memory" if self.mode == "required" else "inference"
        expected = {"image", "prompt", "domain_name", "image_size", "state", state_key}
        if self.conditions is not None:
            expected.add("g2")
        managed = goal_locator(payload) is not None
        if "m3_prediction" in payload and managed:
            expected.add("m3_prediction")
        if set(payload) != expected:
            return False
        if self.conditions is not None:
            if managed:
                self.conditions.validate_request(payload, allow_goal_locator=True)
            else:
                self.conditions.validate_request(payload)
        return True

    def _commit_responses(self, members, caches, *, batch=False):
        # Allocate the complete transaction publication BEFORE any Local commit.
        # Readers/End/ACK use this same actor lock; no response is visible early.
        replacement = dict(self._responses)
        for ticket, cached in zip(members, caches, strict=True):
            replacement[ticket.lease.session_id] = _CommittedResponse(
                request_frontier(ticket.payload, self.mode), cached
            )
        proofs = self._m3_receipts
        publications = [t for t in members if t.m3_publication is not None]
        if publications:
            proofs = dict(proofs)
            for ticket in publications:
                proofs.update(ticket.m3_publication)
            if len(proofs) > MAX_M3_RECEIPTS:
                raise RuntimeError("bounded native M3 receipt capacity exhausted")
            for ticket in publications:
                ticket.m3_commit_entered = True
        if self.mode == "required":
            if batch:
                self.adapter.commit_many(tuple((t.update, c) for t, c in zip(members, caches, strict=True)))
            else:
                self.adapter.commit(members[0].update, caches[0])
        self._responses = replacement
        self._m3_receipts = proofs

    def _reset_session(self, session_id):
        if self.conditions is not None:
            self.conditions.reset(session_id)
        if self.mode == "required":
            self.adapter.reset(session_id)
        self._responses.pop(session_id, None)
        self._m3_leases.pop(session_id, None)
        self._m3_last.pop(session_id, None)
        self._m3_rejected.pop(session_id, None)

    def _response_local(self, update):
        return {"local_memory": self.adapter.status(update)} if self.mode == "required" else {}

    def _schedule(self, ticket):
        self._executor.submit(self._execute, ticket)

    def _pending(self, ticket):
        return self._reply(
            202,
            {
                "request_key": ticket.key,
                "payload_sha256": ticket.payload_sha256,
                "state": ticket.state,
                "server_epoch": self.server_epoch,
            },
        )

    def _result(self, lease, key, payload_sha):
        self._require_m3_owner(lease)
        ticket = self._tickets.get(key)
        failure = self._failed.get(lease.slot_id)
        if failure is not None and failure["request_key"] == key:
            if failure["payload_sha256"] != payload_sha:
                raise ValueError("failed request payload mismatch")
            if (
                ticket is not None and ticket.m3_budget is not None
                and not ticket.quiescent and not self._quarantined
                and lease.slot_id not in self._closing
            ):
                self._expire(ticket)
                return self._pending(ticket)
            return self._reply(409, failure)
        self._usable(lease)
        if lease.session_id in self._m3_leases:
            latest = self._m3_last.get(lease.session_id)
            rejected = self._m3_rejected.get(lease.session_id)
            managed = next((t for t in (ticket, latest, rejected) if t is not None and t.key == key), None)
            if managed is None or managed.payload_sha256 != payload_sha or self.clock() >= managed.deadline:
                raise ValueError("M3 outcome differs from current generation, original payload or deadline")
            if managed.m3_failure is not None:
                return managed.m3_failure
        if ticket is not None:
            if ticket.lease != lease or ticket.payload_sha256 != payload_sha:
                raise ValueError("wrong inference Ticket binding")
            self._expire(ticket)
            if not ticket.quiescent:
                return self._pending(ticket)
        entry = self._responses.get(lease.session_id)
        cached = entry.response if entry else None
        if cached is None or cached.request_key != key:
            raise ValueError("no retained committed response for this inference")
        if cached.payload_sha256 != payload_sha:
            raise ValueError("response replay payload mismatch")
        return Reply(200, cached.body)

    def result(self, proof, key, payload_sha):
        with self._lock:
            return self._result(self._lease(proof), key, payload_sha)

    def acknowledge(self, proof, key, payload_sha):
        with self._lock:
            lease = self._lease(proof)
            result = self._result(lease, key, payload_sha)
            if result.status != 200:
                raise RuntimeError("cannot acknowledge an unfinished inference")
            ticket = self._tickets.get(key)
            if ticket is not None:
                self._release(ticket)
                if ticket.m3_budget is not None:
                    ticket.m3_settlement = "acknowledged"
            return self._reply(200, {"acknowledged": True, "request_key": key})

    def end(self, proof):
        with self._lock:
            lease = self._lease(proof, closed=True)
            slot = lease.slot_id
            if slot not in self._leases:
                return self._end_ack(lease)
            if self._closing.setdefault(slot, "DRAINING") == "DRAINING":
                owned = [ticket for ticket in self._tickets.values() if ticket.lease == lease]
                for ticket in owned:
                    ticket.cancelled = True
                if all(ticket.quiescent for ticket in owned):
                    self._closing[slot] = "READY"
                self._changed.notify_all()
            if self._closing[slot] == "READY":
                self._complete_end_cleanups()
            if self._closing[slot] == "FAILED":
                raise RuntimeError("Session End cleanup failed; owned Server recovery required")
            if self._closing[slot] != "CLEANED":
                return self._reply(202, {"acknowledged": False, "state": "draining", **lease.identity()})
            # Keep the Slot fenced through cleanup until this ACK is issued.
            del self._leases[slot]
            self._closed[slot] = lease
            del self._closing[slot]
            return self._end_ack(lease)

    def _end_ack(self, lease):
        evidence = {}
        if self._m3_end is not None and self._m3_end[0] == lease.session_id:
            evidence["native_end_ref"] = self._m3_end[1]
        return self._reply(200, {"acknowledged": True, **lease.identity(), **evidence})

    def _record_m3_end(self, lease, local_commit):
        body = {
            "schema": "psm_m3_native_end_v1",
            "lease_identity_sha256": digest(lease.identity()),
            "policy_session_id": lease.session_id,
            "native_episode_id": lease.episode_id,
            "server_epoch": lease.server_epoch,
            "L": 0 if local_commit is None else local_commit.frontier,
            "quiescent": True,
            "local_cleared": True,
            "acknowledged": True,
        }
        ref, row = self._m3_ref("NativeEndV1", body)
        self._m3_receipts[ref["artifact_id"]] = row
        self._m3_end = lease.session_id, ref

    def _complete_end_cleanups(self):
        # Called under the actor lock at a proven idle point or at the end of
        # executor work. Take the model lock without blocking: an executor
        # acquiring the two locks in the opposite order must be able to proceed.
        if self._busy or self._quarantined or not self._closing:
            return
        ready = [slot for slot, state in self._closing.items() if state == "READY"]
        if not ready or not self._model_lock.acquire(blocking=False):
            return
        try:
            for slot in ready:
                lease = self._leases[slot]
                try:
                    for ticket in tuple(self._tickets.values()):
                        if ticket.lease == lease:
                            self._release(ticket)
                    local_commit = self._responses.get(lease.session_id)
                    self._reset_session(lease.session_id)
                    if lease.session_id == self._m3_deployment_session and not self._m3_owner_lost:
                        self._record_m3_end(lease, local_commit)
                except BaseException:
                    self._closing[slot] = "FAILED"
                    self._quarantined = True
                    logging.getLogger(__name__).exception("Session End cleanup failed for Slot %s", slot)
                    return
                self._closing[slot] = "CLEANED"
        finally:
            self._model_lock.release()

    def _fence(self, ticket):
        self._usable(ticket.lease)
        self._lease(asdict(ticket.lease))
        self._expire(ticket)

    def _execute(self, ticket):
        committed, drained, abort_failed = False, False, False
        # Quiescence is published only AFTER releasing the model-owner mutex.
        with self._model_lock:
            try:
                with self._lock:
                    self._busy = True
                    ticket.state = "SEALED"
                    self._fence(ticket)
                if self.conditions is not None:
                    self.conditions.record_queue(self.clock() - ticket.enqueued_at)
                if self.mode == "required":
                    ticket.update = self._prepare_local(ticket)
                with self._lock:
                    ticket.state = "PREPARED"
                    self._fence(ticket)
                    ticket.state = "GENERATING"
                with policy_context((ticket,)):
                    action = self.generate(ticket.payload, ticket.update)
                if (
                    not isinstance(action, list)
                    or len(action) != 16
                    or any(not isinstance(row, list) or len(row) != 15 for row in action)
                    or any(type(v) not in (float, int) or not math.isfinite(v) for row in action for v in row)
                ):
                    raise ValueError("generation must return finite [16,15] raw actions")
                body = json_bytes(
                    {
                        "protocol": self.protocol,
                        "local_memory_mode": self.mode,
                        "request_key": ticket.key,
                        "payload_sha256": ticket.payload_sha256,
                        "assignment": ticket.lease.identity(),
                        "frontier": request_frontier(ticket.payload, self.mode),
                        "action": action,
                        **self._response_local(ticket.update),
                        **self._m3_publication_fields(ticket),
                        "native_batch": {"size": 1, "index": 0},
                        "media": {"status": "disabled"},
                    }
                )
                if len(body) > MAX_RESPONSE:
                    raise ValueError("bounded serialized response exceeded")
                cached = CachedMemoryResponse(ticket.key, ticket.payload_sha256, body)
                self.quiesce()  # Device work must complete BEFORE state publication.
                drained = True
                with self._lock:
                    ticket.state = "VALIDATED"
                    self._fence(ticket)
                    self._commit_responses([ticket], [cached])
                    committed = True
                    ticket.state = "COMMITTED"
            except BaseException as error:
                stage = ticket.state
                if not committed and self.mode == "required":
                    try:
                        self.adapter.abort(ticket.update)
                    except BaseException:
                        abort_failed = True
                with self._lock:
                    self._failed[ticket.lease.slot_id] = {
                        "request_key": ticket.key,
                        "payload_sha256": ticket.payload_sha256,
                        "state": "QUARANTINED" if abort_failed else "ABORTED",
                        "failed_stage": stage,
                        "error_type": type(error).__name__,
                        "error": str(error)[:2048],
                        "traceback": traceback.format_exc()[-16384:],
                    }
                    if not committed:
                        ticket.state = "ABORTED"
                logging.getLogger(__name__).exception("Session inference failed at %s key=%s", stage, ticket.key)
            finally:
                if not drained:
                    try:
                        self.quiesce()
                        drained = True
                    except BaseException:
                        logging.getLogger(__name__).exception("Model quiescence unproven; Server quarantined")
        with self._lock:
            if not drained or abort_failed:
                self._quarantined = True
                if ticket.lease.slot_id in self._failed:
                    self._failed[ticket.lease.slot_id].update(state="QUARANTINED", quiescent=False)
                self._changed.notify_all()
                return  # Retain unresolved ownership/candidates until Server decommission.
            ticket.quiescent = True
            if ticket.lease.slot_id in self._failed:
                self._failed[ticket.lease.slot_id]["quiescent"] = True
            self._busy = False
            ticket.update = None
            if not committed:
                self._settle_m3_abort(ticket)
                self._release(ticket)
            self._complete_end_cleanups()
            self._changed.notify_all()

    def close(self, timeout_s=10.0) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._lock:
            self._stopping = True
            for ticket in self._tickets.values():
                ticket.cancelled = True
            while (self._busy or any(not t.quiescent for t in self._tickets.values())) and not self._quarantined:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._changed.wait(remaining)
            safe = not self._busy and all(t.quiescent for t in self._tickets.values()) and not self._quarantined
            if safe:
                try:
                    for ticket in tuple(self._tickets.values()):
                        self._release(ticket)
                    for lease in tuple(self._leases.values()):
                        if self._closing.get(lease.slot_id) != "CLEANED":
                            self._reset_session(lease.session_id)
                        self._closed[lease.slot_id] = lease
                    self._leases.clear()
                    self._closing.clear()
                except BaseException:
                    self._quarantined = True
                    safe = False
        self._executor.shutdown(wait=False, cancel_futures=False)
        return safe
