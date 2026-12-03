"""Bounded client for the opt-in B=1 Session transaction API, not a simulator."""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Callable

import requests

from cosmos_framework.inference.robocasa_m3_prediction import (
    GOALS,
    PREDICTIONS,
    capabilities,
    goal_locator,
    prediction_identity,
    prediction_wire,
    receipt_ref,
)
from cosmos_framework.inference.robocasa_session_transactions import (
    digest,
    json_bytes,
    monotonic_clock_domain,
    original_deadline,
    protocol_for_mode,
    request_frontier,
    transaction_capacity,
)


class NativeSettlementError(RuntimeError):
    """A negative native disposition, accepted only through the trusted observer."""

    def __init__(self, value):
        self.value = value
        self.verified = False
        super().__init__("M3 inference returned a negative native settlement")


class TransactionPolicyClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_s=600.0,
        transport=None,
        batch_profile=False,
        max_batch_size=1,
        local_memory_mode="required",
        capacity_profile="legacy8",
        cancelled=None,
        clock=time.monotonic,
        pause: Callable[[float], None] = time.sleep,
    ):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("positive client deadline required")
        if type(max_batch_size) is not int or not 1 <= max_batch_size <= transaction_capacity(capacity_profile):
            raise ValueError("bounded native batch cap required")
        self.batch_profile, self.max_batch_size = batch_profile, max_batch_size
        self.capacity_profile = capacity_profile
        self.cancelled = cancelled or (lambda: False)
        self.mode = local_memory_mode
        self.protocol = protocol_for_mode(self.mode)
        self.base_url, self.timeout_s = base_url.rstrip("/"), timeout_s
        self._original_timeout_cap_s = timeout_s
        self.transport = transport if transport is not None else requests.Session()
        self.clock, self.pause = clock, pause
        self.clock_domain = monotonic_clock_domain()
        self.lease = None
        self._registration_pending = False
        self.agreed_capabilities = frozenset()
        self.registration_ack = None
        self.last_end_ack = None

    def _call(self, method, path, deadline, *, on_retry=None, managed=False, **kwargs):
        while True:
            if self.cancelled():
                raise RuntimeError("coordinator cancelled transaction")
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise TimeoutError("original transaction deadline exhausted")
            try:
                from cosmos_framework.inference.robocasa_feature_trace import span

                with span("policy_http", producer="sim", method=method, path=path):
                    response = self.transport.request(method, self.base_url + path, timeout=remaining, **kwargs)
                if response.status_code not in (429, 503):
                    break
            except (requests.Timeout, requests.ConnectionError):
                pass
            if self.clock() < deadline and on_retry is not None:
                on_retry()
            self.pause(min(0.02, max(0, deadline - self.clock())))
        if self.clock() >= deadline:
            raise TimeoutError("original transaction deadline exhausted during transport")
        if response.status_code not in (200, 202):
            self.last_error = response.json()
            if (
                managed and response.status_code == 409
                and isinstance(self.last_error, dict) and "settlement_ref" in self.last_error
            ):
                if self.clock() >= deadline:
                    raise TimeoutError("original transaction deadline exhausted during settlement decoding")
                raise NativeSettlementError(self.last_error)
            raise RuntimeError(f"transaction API rejected request: HTTP {response.status_code}: {self.last_error}")
        with span("policy_http_decode", producer="sim", path=path):
            value = response.json()
        if self.clock() >= deadline:
            raise TimeoutError("original transaction deadline exhausted during response decoding")
        if not isinstance(value, dict):
            raise ValueError("transaction JSON object required")
        return response.status_code, value

    def register(self, registration: dict, owner_token: str):
        if self.lease is not None or self._registration_pending:
            raise RuntimeError("prior Session has not received End ACK")
        requested = capabilities(registration.get("capabilities", ()))
        self._registration_pending = True
        _, value = self._call(
            "POST",
            "/v2/session/register",
            self.clock() + self.timeout_s,
            json=registration,
            headers={"X-Cosmos-Owner": owner_token},
        )
        if value.get("prediction_clock_domain") != self.clock_domain:
            raise ValueError("registration prediction clock domain mismatch")
        self._check_mode(value)
        lease = value.get("lease")
        if (
            not isinstance(lease, dict)
            or any(lease.get(k) != v for k, v in registration.items() if k != "capabilities")
            or capabilities(value.get("capabilities", ())) != requested
        ):
            raise ValueError("registration ACK identity/capability mismatch")
        self._bind_registration_ack(value)
        self.last_end_ack = None
        self.lease = lease
        self._registration_pending = False
        return dict(lease)

    def bind_assignment(self, ack):
        """Adopt only the coordinator's exact registration ACK, never auto-register."""
        from cosmos_framework.inference.robocasa_session_transactions import SessionLease

        if self.lease is not None or self._registration_pending:
            raise RuntimeError("previous assignment unresolved")
        if not isinstance(ack, dict) or ack.get("prediction_clock_domain") != self.clock_domain:
            raise ValueError("assignment clock domain mismatch")
        self._check_mode(ack)
        lease = ack.get("lease")
        if not isinstance(lease, dict) or set(lease) != set(SessionLease.__dataclass_fields__):
            raise ValueError("exact coordinator assignment required")
        self._bind_registration_ack(ack)
        self.last_end_ack = None
        self.lease = json.loads(json_bytes(lease))
        return dict(self.lease)

    def _bind_registration_ack(self, ack):
        agreed = capabilities(ack.get("capabilities", ()))
        if agreed and self.mode != "required":
            raise ValueError("negotiated M3 requires Local required")
        self.agreed_capabilities = agreed
        self.registration_ack = json.loads(json_bytes(ack))

    def _check_mode(self, value):
        if value.get("capacity_profile", "legacy8") != self.capacity_profile:
            raise ValueError("assignment transaction capacity profile mismatch")
        # Existing required v1 ACKs remain readable. The new No-TTT protocol
        # requires an explicit mode/profile, never an automatic fallback.
        if self.mode == "off" and ("local_memory_mode" not in value or "profile" not in value):
            raise ValueError("explicit No-TTT assignment mode/profile required")
        if (value.get("local_memory_mode", "required"), value.get("profile", self.protocol)) != (
            self.mode,
            self.protocol,
        ):
            raise ValueError("assignment Local-TTT mode/profile mismatch")

    def _batch_valid(self, batch):
        if not self.batch_profile:
            return batch == {"size": 1, "index": 0}
        return (
            isinstance(batch, dict)
            and set(batch) == {"id", "size", "index"}
            and isinstance(batch["id"], str)
            and len(batch["id"]) == 32
            and all(c in "0123456789abcdef" for c in batch["id"])
            and type(batch["size"]) is int
            and 1 <= batch["size"] <= self.max_batch_size
            and type(batch["index"]) is int
            and 0 <= batch["index"] < batch["size"]
        )

    def predict(self, payload: dict, *, budget: dict | None = None, observe=None, on_retry=None):
        """Observe verified model commit and delivery separately from executable return."""
        # Freeze before encoding/upload; retries reuse these exact absolute values.
        if budget is None:
            started_at = self.clock()
            deadline = started_at + self.timeout_s
            budget = {"clock_domain": self.clock_domain, "started_at": started_at, "deadline": deadline}
        else:
            # C freezes this at the successful action boundary, before history
            # flush/IPC. Validate against the configured cap, not a later
            # remaining-Episode timeout, and never start another budget here.
            budget = json.loads(json_bytes(budget))
            deadline = original_deadline(budget, self.clock_domain, self.clock(), self._original_timeout_cap_s)
        if self.lease is None:
            raise RuntimeError("register a fresh admitted Episode first")
        raw = json_bytes(payload)
        # Frozen bytes prevent retry/ACK from binding a later-mutated caller object.
        payload = json.loads(raw)
        frontier = request_frontier(payload, self.mode)
        identity = {k: v for k, v in self.lease.items() if k != "capability"}
        managed = goal_locator(payload) is not None
        prediction = prediction_identity(payload["m3_prediction"]) if "m3_prediction" in payload else None
        if (
            managed != (GOALS in self.agreed_capabilities)
            or (prediction is not None) != (PREDICTIONS in self.agreed_capabilities)
            or (managed and observe is None)
        ):
            raise ValueError("M3 input lacks an exact negotiated capability and trusted observer")
        expected_key = digest(prediction_wire(self.protocol, identity, frontier, prediction))
        expected_sha = hashlib.sha256(raw).hexdigest()
        request = {"request_key": expected_key, "payload_sha256": expected_sha, "frontier": frontier}
        if managed:
            request = {**request, "deadline": deadline, "m3_prediction": prediction}
        if observe is not None:
            observe("request", request)
        try:
            result = self._request_inference(
                payload, budget, deadline, request, observe if managed else None, on_retry
            )
        except NativeSettlementError as error:
            proof = error.value
            disposition = proof.get("disposition")
            if (
                proof.get("request_key") != expected_key
                or proof.get("payload_sha256") != expected_sha
                or proof.get("quiescent") is not True
                or disposition not in ("rejected", "aborted")
                or proof.get("admitted") is not (disposition == "aborted")
            ):
                raise ValueError("negative native settlement identity mismatch") from error
            ref = receipt_ref(proof["settlement_ref"])
            observe(disposition, {**request, "settlement_ref": ref})
            error.verified = True
            raise
        if (
            result.get("protocol") != self.protocol
            or result.get("request_key") != expected_key
            or result.get("payload_sha256") != expected_sha
            or result.get("assignment") != identity
            or result.get("frontier") != frontier
        ):
            raise ValueError("committed inference identity mismatch")
        local = result.get("local_memory", {})
        action = result.get("action")
        local_valid = (
            (
                local.get("session_id") == self.lease["session_id"]
                and local.get("episode_id") == self.lease["episode_id"]
                and local.get("consumer_step") == frontier
            )
            if self.mode == "required"
            else ("local_memory" not in result and result.get("local_memory_mode") == "off")
        )
        if (
            not local_valid
            or not self._batch_valid(result.get("native_batch"))
            or not isinstance(action, list)
            or len(action) != 16
            or any(not isinstance(row, list) or len(row) != 15 for row in action)
            or any(type(v) not in (float, int) or not math.isfinite(v) for row in action for v in row)
        ):
            raise ValueError("committed action/Local status contract mismatch")
        if managed:
            if result.get("m3_prediction") != prediction or ("m3_prediction" in result) != (prediction is not None):
                raise ValueError("committed M3 prediction identity mismatch")
            request["model_publication_ref"] = receipt_ref(result.get("model_publication_ref"))
        if observe is not None:
            observe("commit", result)
        _, ack = self._call(
            "POST",
            "/v2/inference/ack",
            deadline,
            on_retry=on_retry,
            json={"lease": self.lease, "request_key": expected_key, "payload_sha256": expected_sha},
        )
        if ack.get("acknowledged") is not True or ack.get("request_key") != expected_key:
            raise ValueError("delivery ACK mismatch")
        if observe is not None:
            observe("delivery_ack", request)
        return result

    def _request_inference(self, payload, budget, deadline, request, managed_observer, on_retry):
        key, body_sha = request["request_key"], request["payload_sha256"]
        managed = managed_observer is not None
        admitted = False
        status, result = self._call(
            "POST",
            "/v2/inference",
            deadline,
            managed=managed,
            on_retry=on_retry,
            json={"lease": self.lease, "payload": payload, "budget": budget},
        )
        while status == 202:
            if result.get("request_key") != key or result.get("payload_sha256") != body_sha:
                raise ValueError("inference Ticket binding mismatch")
            if managed:
                if result.get("server_epoch") != self.lease["server_epoch"]:
                    raise ValueError("managed Ticket server epoch mismatch")
                if not admitted and result.get("state") in {
                    "QUEUED", "SEALED", "PREPARED", "GENERATING", "VALIDATED", "COMMITTED", "ABORTED",
                }:
                    managed_observer("admitted", request)
                    admitted = True
            self.pause(min(0.02, max(0, deadline - self.clock())))
            status, result = self._call(
                "GET",
                f"/v2/inference/{key}",
                deadline,
                managed=managed,
                on_retry=on_retry,
                headers={
                    "X-Cosmos-Assignment": json_bytes(self.lease).decode(),
                    "X-Cosmos-Payload-SHA256": body_sha,
                },
            )
        return result

    def end(self):
        if self.lease is None:
            if self._registration_pending:
                raise RuntimeError("registration ownership unresolved; owned Server recovery required")
            return
        deadline = self.clock() + self.timeout_s
        while True:
            status, reply = self._call("POST", "/v2/session/end", deadline, json={"lease": self.lease})
            if reply.get("acknowledged") is True:
                if status != 200 or any(reply.get(k) != v for k, v in self.lease.items() if k != "capability"):
                    raise ValueError("Session End ACK identity mismatch")
                if "native_end_ref" in reply:
                    if not self.agreed_capabilities:
                        raise ValueError("native End evidence requires the negotiated capability")
                    receipt_ref(reply["native_end_ref"])
                self.last_end_ack = json.loads(json_bytes(reply))
                self.lease = None
                self.agreed_capabilities = frozenset()
                self.registration_ack = None
                return
            if status != 202 or reply.get("acknowledged") is not False:
                raise ValueError("invalid deferred Session End reply")
            self.pause(min(0.02, max(0, deadline - self.clock())))
