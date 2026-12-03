"""Policy-side application surface for the deployment's authenticated M3 bridge."""

from __future__ import annotations

import time
from threading import Lock

from cosmos_framework.inference.robocasa_m3_prediction import (
    GOALS,
    LOCATOR,
    PREDICTIONS,
    capabilities,
    is_sha,
    receipt_ref,
)
from cosmos_framework.inference.robocasa_session_transactions import SessionLease, digest, json_bytes, strict_json

NATIVE_PROOFS = frozenset({
    "NativeTicketBindingV1",
    "VerifiedPredictionContextV1",
    "NativeSettlement",
    "ActualPolicyConditionV1",
    "ModelPublicationV1",
    "NativeEndV1",
})
LEASE_FIELDS = frozenset(SessionLease.__dataclass_fields__) - {"capability"}
TICKET_LOOKUP = frozenset({"lease_identity_sha256", "policy_session_id", "request_key", "payload_sha256"})


def exact_object(value, fields):
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError("invalid private M3 owner message")
    return value


def copy_object(value):
    return strict_json(json_bytes(value))


class RemotePolicyAuthority:
    """Only per-Ticket Root verification and Provider evidence cross this boundary."""

    def __init__(self, call, origin, clock_domain):
        self._call = call
        self.origin = copy_object(origin)
        self.domain = clock_domain
        self._retired = False
        self._selection = None
        self._lock = Lock()

    def _root(self, operation, body, ticket, *, deadline=None):
        wire = ticket["deadline"]
        deadline_ns = wire["monotonic_ns"]
        if (
            wire["clock_id"] != self.domain
            or type(deadline_ns) is not str
            or not deadline_ns.isascii()
            or not deadline_ns.isdecimal()
            or not deadline_ns or len(deadline_ns) > 20
            or str(int(deadline_ns)) != deadline_ns
        ):
            raise ValueError("foreign native Ticket clock")
        stop = int(deadline_ns)
        self._live()
        if time.monotonic_ns() >= stop:
            raise TimeoutError("native Ticket deadline exhausted")
        try:
            cap = stop / 10**9
            result = self._call(operation, body, deadline=cap if deadline is None else min(deadline, cap))
        except TimeoutError:
            raise TimeoutError("private Root verification deadline exhausted") from None
        except (ConnectionError, OSError):
            raise ConnectionError("private Root owner endpoint unavailable") from None
        except Exception:
            raise ValueError("private Root owner rejected the scoped operation") from None
        self._live()
        if time.monotonic_ns() >= stop:
            raise TimeoutError("late Root verification")
        return result

    def _live(self):
        with self._lock:
            if self._retired:
                raise RuntimeError("native M3 owner has retired")

    def verify_goal(self, locator, native_ticket, g2_identity, *, deadline):
        result = exact_object(self._root("verify_goal", {
            "locator": locator, "native_ticket": native_ticket, "g2_identity": g2_identity,
        }, native_ticket, deadline=deadline), ("verified_context", "effective_text", "goal_text_recipe", "activation_S"))
        verified = result["verified_context"]
        pointer = verified["prediction_context_ref"]
        if (
            verified.get("schema") != "psm_m3_verified_prediction_context_v1"
            or verified["ticket"] != native_ticket
            or verified["decision_F"] != native_ticket["F"]
            or locator != {"kind": LOCATOR, **receipt_ref(pointer)}
            or receipt_ref(verified["origin_ref"])["sha256"] != digest(self.origin)
            or any(verified["scope"].get(name) != value for name, value in self.origin["scope"].items())
        ):
            raise ValueError("Root result differs from the actual native Ticket or Episode")
        return result

    def provider_input(self, verified_context, g2_identity, spatial_source, top_variant):
        result = self._root("provider_input", {
            "verified_context": verified_context, "g2_identity": g2_identity,
            "spatial_source": spatial_source, "top_variant": top_variant,
        }, verified_context["ticket"])
        return exact_object(result, ("task_set", "selection_policy"))

    def publish_provider_selection(self, verified_context, ordered_views, reader_input, selection_policy_ref):
        result = exact_object(self._root("publish_provider_selection", {
            "verified_context": verified_context, "ordered_views": ordered_views,
            "reader_input": reader_input, "selection_policy_ref": selection_policy_ref,
        }, verified_context["ticket"]), ("provider_selection_ref", "selection"))
        ref, selection = receipt_ref(result["provider_selection_ref"]), result["selection"]
        if (
            ref["sha256"] != digest(selection)
            or receipt_ref(selection["verified_context_ref"])["sha256"] != digest(verified_context)
            or selection["ticket"] != verified_context["ticket"]
            or selection["publication"] != verified_context["available_publication"]
            or selection["stable_goal_key"] != verified_context["stable_goal_key"]
            or selection["selection_policy_ref"] != selection_policy_ref
            or receipt_ref(selection["ordered_views_ref"])["sha256"] != digest(ordered_views)
        ):
            raise ValueError("Provider receipt differs from the submitted actual selection")
        reader = {**reader_input, "ordered_views_ref": selection["ordered_views_ref"]}
        if receipt_ref(selection["reader_input_ref"])["sha256"] != digest(reader):
            raise ValueError("Provider receipt differs from the submitted actual Reader input")
        evidence = copy_object(result)
        with self._lock:
            if self._retired:
                raise RuntimeError("native M3 owner has retired")
            if self._selection is not None and self._selection["selection"]["ticket"] == selection["ticket"]:
                if self._selection != evidence:
                    raise ValueError("Provider receipt changed within this native Ticket")
            self._selection = evidence
        return result

    def selection_evidence(self, verified, selected_ref):
        with self._lock:
            evidence = self._selection
            if (
                self._retired or evidence is None or evidence["provider_selection_ref"] != selected_ref
                or evidence["selection"]["ticket"] != verified["ticket"]
            ):
                raise ValueError("no matching authorized Provider selection")
            return copy_object(evidence["selection"])

    def retire(self):
        with self._lock:
            self._retired = True
            self._selection = None


class PolicyM3Owner:
    """Methods are reachable only via the deployment's authenticated endpoint."""

    def __init__(self, service, call, supported):
        self._service = service
        self._call = call
        self._authority = None
        self._retired = False
        self._identity = None
        self._end_ref = None
        self._lock = Lock()
        self._capabilities = service.enable_m3(supported)

    @property
    def transactions(self):
        return self._service.transactions

    def dispatch(self, operation, body):
        with self._lock:
            if operation == "install_policy_owner":
                return self._install(body)
            if operation == "retire_policy_owner":
                return self._retire(body)
            if operation != "read_native_proof" or self._authority is None or self._retired:
                raise ValueError("owner operation requires an active native deployment")
            exact_object(body, ("kind", "lookup"))
            kind, lookup = body["kind"], body["lookup"]
            if type(kind) is not str or kind not in NATIVE_PROOFS:
                raise ValueError("unsupported native owner proof")
            if kind == "NativeTicketBindingV1":
                exact_object(lookup, TICKET_LOOKUP)
                if (
                    lookup["lease_identity_sha256"] != digest(self._identity)
                    or lookup["policy_session_id"] != self._identity["session_id"]
                    or not is_sha(lookup["request_key"]) or not is_sha(lookup["payload_sha256"])
                ):
                    raise ValueError("foreign native Ticket lookup")
            else:
                lookup = receipt_ref(lookup)
            return {"proof": self.transactions.read_m3_proof(kind, lookup)}

    def _install(self, body):
        exact_object(body, ("lease_identity", "origin", "capabilities"))
        identity = copy_object(exact_object(body["lease_identity"], LEASE_FIELDS))
        selected = capabilities(body["capabilities"])
        if self._authority is not None or self._retired or not selected or not selected <= self._capabilities:
            raise ValueError("native owner requires one negotiated Episode")
        authority = RemotePolicyAuthority(self._call, body["origin"], self.transactions.clock_domain)
        self._service.install_deployment_m3(authority, identity, selected)
        self._identity, self._authority = identity, authority
        return {"installed": True}

    def _retire(self, body):
        exact_object(body, ("lease_identity", "native_end_ref"))
        ref = receipt_ref(body["native_end_ref"])
        if self._identity is None or body["lease_identity"] != self._identity:
            raise ValueError("foreign managed Episode retirement")
        if self._retired and self._end_ref == ref:
            return {"retired": True}
        self.transactions.retire_deployment_m3(self._identity, ref)
        self._authority.retire()
        self._retired, self._end_ref = True, ref
        return {"retired": True}

    def abandon(self):
        """Close owner evidence when the private process peer is gone."""
        with self._lock:
            if self._retired:
                return
            if self._authority is not None:
                self._authority.retire()
            self.transactions.abandon_deployment_m3(self._identity)
            self._retired = True


def open_policy_owner_endpoint(bootstrap_fd):
    """Consume the explicit inherited descriptor using the shared Root bridge."""
    if type(bootstrap_fd) is not int or bootstrap_fd < 3:
        raise ValueError("expected a private Policy owner bootstrap descriptor")
    from m3_owner_ipc import open_owner_bridge

    return open_owner_bridge(bootstrap_fd, role="policy")


def bind_policy_owner(service, endpoint, supported=(GOALS, PREDICTIONS)):
    """Attach the Child application to the authenticated duplex endpoints."""
    owner = PolicyM3Owner(service, endpoint.call, supported)
    try:
        endpoint.start(owner.dispatch, on_peer_loss=owner.abandon)
    except BaseException:
        owner.abandon()
        raise
    return _PolicyOwnerBinding(owner, endpoint)


class _PolicyOwnerBinding:
    def __init__(self, owner, endpoint):
        self.owner, self.endpoint = owner, endpoint

    def close(self):
        try:
            self.owner.abandon()
        finally:
            self.endpoint.close()
