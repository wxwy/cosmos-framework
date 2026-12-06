"""Private native M3 wire and ticket context. Legacy payloads stay unchanged."""

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

GOALS = "m3_1_goal_context_v1"
PREDICTIONS = "m3_2_prediction_v1"
CAPABILITIES = frozenset((GOALS, PREDICTIONS))
LOCATOR = "m3_1_goal_context_ref_v1"
PREDICTION = "psm_m3_prediction_v1"
INITIAL_GOAL_LANGUAGE_VERSION = "g2_initial_goal_spatial_context_v1"
INITIAL_GOAL_SCOPE_FIELDS = (
    "environment_id", "scene_id", "episode_id", "task_id", "subtask_id", "revision",
)
PREDICTION_FIELDS = {
    "schema", "activation_id", "revision", "run_id", "permit_generation", "prediction_generation", "predecessor_key",
}
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_current = ContextVar("native_m3_tickets", default=())


def is_sha(value):
    return type(value) is str and _SHA.fullmatch(value) is not None


def receipt_ref(value):
    if (
        type(value) is not dict or set(value) != {"artifact_id", "sha256"}
        or type(value["artifact_id"]) is not str or not 0 < len(value["artifact_id"]) <= 768
        or not is_sha(value["sha256"])
    ):
        raise ValueError("exact native receipt reference required")
    return dict(value)


def capabilities(value):
    if not isinstance(value, (tuple, list, set, frozenset)) or any(type(item) is not str for item in value):
        raise ValueError("exact M3 capability names required")
    selected = frozenset(value)
    if len(value) != len(selected) or not selected <= CAPABILITIES or (PREDICTIONS in selected and GOALS not in selected):
        raise ValueError("invalid M3 capability agreement")
    return selected


def prediction_identity(value):
    if type(value) is not dict or set(value) != PREDICTION_FIELDS or value["schema"] != PREDICTION:
        raise ValueError("exact M3 prediction identity required")
    for k in ("activation_id", "run_id"):
        v = value[k]
        if type(v) is not str or not 0 < len(v) <= 128 or any(ord(c) < 32 for c in v):
            raise ValueError("invalid M3 owner identity")
    if any(type(value[k]) is not int or value[k] < 1 for k in ("revision", "permit_generation", "prediction_generation")):
        raise ValueError("positive exact M3 generation and revision required")
    if value["predecessor_key"] is not None and not is_sha(value["predecessor_key"]):
        raise ValueError("invalid M3 predecessor key")
    return dict(value)


def goal_locator(payload):
    g2 = payload.get("g2")
    ref = g2.get("static_text") if type(g2) is dict else None
    if type(ref) is not dict or ref.get("kind") != LOCATOR:
        return None
    if set(ref) != {"kind", "artifact_id", "sha256"} or not is_sha(ref["sha256"]):
        raise ValueError("exact M3 goal reference required")
    if type(ref["artifact_id"]) is not str or not 0 < len(ref["artifact_id"]) <= 768:
        raise ValueError("invalid M3 goal artifact ID")
    return dict(ref)


def prediction_wire(protocol, lease_identity, frontier, prediction=None):
    wire = {"protocol": protocol, **lease_identity, "frontier": frontier}
    if prediction is not None:
        wire["m3_prediction"] = prediction_identity(prediction)
    return wire


@dataclass(frozen=True)
class VerifiedGoalText:
    enhanced_instruction: str
    context_scope: str
    identity: str
    template_identity: str
    training_template_identity: str


def matches_initial_goal_origin(text, verified, native_scene_id):
    """Check the sealed F0 text origin against this private goal context."""
    from cosmos_framework.evaluation.robocasa_v2.contract import digest

    scope = verified["scope"]
    original = text["original_instruction"]
    return (
        verified["schema"] == "psm_m3_verified_prediction_context_v1"
        and type(scope["revision"]) is int and scope["revision"] == 1
        and scope["task_id"] == text["task_class"] == "NavigateKitchen"
        and original == "Navigate to the dishwasher."
        and type(text["spatial_frame"]) is int and text["spatial_frame"] == 0
        and text["augmented_instruction"].startswith(
            f"Task: {original}\nInitial spatial context (world frame; metres; episode frame 0):"
        )
        and text.get("initial_goal_origin") == {
            "scope": {key: scope[key] for key in INITIAL_GOAL_SCOPE_FIELDS},
            "native_scene_id": native_scene_id,
            "source_sha256": verified["available_publication"]["source_sha256"],
            "initial_context_identity": digest({
                "original_instruction": original,
                "augmented_instruction": text["augmented_instruction"],
                "recipe_id": text["recipe"]["base_recipe"]["recipe_id"],
            }),
        }
    )


@dataclass
class ModelContext:
    """Request-local authority used by the existing Policy call, outside its wire payload."""

    verified: dict
    authority: object
    local_before: int
    task_text: VerifiedGoalText
    condition: dict | None = None
    publication: dict | None = None


@contextmanager
def policy_context(tickets):
    token = _current.set(tuple((t.payload, t.m3_context) for t in tickets if t.m3_context is not None))
    try:
        yield
    finally:
        _current.reset(token)


def model_context(payload):
    for admitted, context in _current.get():
        if payload is admitted:
            return context
    return None
