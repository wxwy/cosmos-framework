# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Read sealed rank-local optimizer transactions against the native train catalog."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import fields, is_dataclass
from pathlib import Path

from cosmos_framework.model.generator.mot.local_memory_segment import SegmentIdentity
from cosmos_framework.model.generator.mot.robocasa_exact_window_local import (
    ExactWindowCatalogFrontier,
    ExactWindowGroupedPlan,
    ExactWindowLocalCatalog,
    ExactWindowRankPlanner,
    ExactWindowSegmentRequest,
    ExactWindowSlotFrontier,
)

_COLUMNS = ["slot", "uid", "occurrence_index", "cursor", "segment_id", "valid_count", "terminal"]


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate fixed plan field {key!r}")
        result[key] = value
    return result


def _invalid_constant(token):
    raise ValueError(f"nonfinite JSON number {token}")


def _json(raw):
    obj = json.loads(raw, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)
    if type(obj) is not dict:
        raise ValueError("fixed plan JSON object required")
    return obj


def _sha256(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def _verified(path, digest):
    expected = _sha256(digest)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"fixed plan SHA-256 mismatch: {path.name}")
    return data


def _exact(actual, expected):
    """Compare JSON values and native frozen resume records without bool/int coercion."""
    if actual is expected:
        return True
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, (tuple, list)):
        return len(actual) == len(expected) and all(_exact(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict):
        # In particular a scheduler key of False must not stand for stable slot 0.
        return {(type(k), k) for k in actual} == {(type(k), k) for k in expected} and all(
            _exact(actual[k], v) for k, v in expected.items()
        )
    if is_dataclass(expected):
        return all(_exact(getattr(actual, f.name), getattr(expected, f.name)) for f in fields(expected))
    return actual == expected


def _check_catalog(catalog, sealed, identities, world_size):
    if (
        set(sealed) != {"identities", "episodes"}
        or type(identities) is not dict
        or not _exact(sealed["identities"], identities)
    ):
        raise ValueError("fixed catalog identity mismatch")
    for digest in identities.values():
        _sha256(digest)
    active_ids = {
        "cache_corpus_digest": catalog.cache_corpus_digest,
        "cache_manifest_sha256": catalog.manifest_digest,
        "source_binding_digest": catalog.source_binding_digest,
    }
    # The native formal recipe has already certified this provider. Compare metadata
    # only; accessing provider.data[key] here would load the actual episode payload.
    adapter = getattr(catalog.raw, "g2_adapter", None)
    joint_rows = None
    if adapter is not None:
        provider = adapter.provider
        active_ids.update(
            data_identity=provider.identity,
            split_identity=provider.split_identity,
            snapshot_identity=provider.snapshot_identity,
        )
        train = {(ep.task_class, ep.key.episode_index) for ep in catalog.episodes}
        if train != provider.train_episode_keys or train.intersection(provider.val_episode_keys):
            raise ValueError("fixed plan requires the complete certified training split")
        joint_rows = provider.data.rows
    if any(identities.get(key) != value for key, value in active_ids.items()):
        raise ValueError("fixed plan differs from the runtime catalog or provider")

    records = sealed["episodes"]
    if type(records) is not list or len(records) != len(catalog.episodes) or len(catalog.by_uid) != len(records):
        raise ValueError("fixed catalog must match the entire live train roster")
    for row, episode in zip(records, catalog.episodes, strict=True):
        if type(row) is not dict or catalog.by_uid.get(episode.uid) is not episode:
            raise ValueError("fixed catalog episode capability mismatch")
        joint = _sha256(row.get("joint_sha256"))
        if (
            joint_rows is not None
            and joint_rows[episode.task_class, episode.key.episode_index]["joint_sha256"] != joint
        ):
            raise ValueError("fixed catalog certified joint identity mismatch")
        expected = {
            "uid": episode.uid,
            "task": episode.task_class,
            "task_slug": episode.key.task_slug,
            "episode_index": episode.key.episode_index,
            "flat_start": episode.flat_start,
            "window_count": episode.window_count,
            "segment_count": episode.segment_count,
            "source_digest": episode.source_digest,
            "joint_sha256": joint,
            "rank": int(hashlib.sha256(episode.uid.encode()).hexdigest(), 16) % world_size,
        }
        if not _exact(row, expected):
            raise ValueError(f"fixed catalog source, geometry or rank differs for {episode.uid}")


class FixedBatchPlanRankPlanner(ExactWindowRankPlanner):
    """Pure prefix-indexed reader. Only the native optimizer transaction commits a frontier."""

    mode = "fixed_batch_plan_v1"

    def __init__(
        self,
        catalog: ExactWindowLocalCatalog,
        *,
        rank: int,
        world_size: int,
        b_stream: int,
        active_ga: int,
        seed: int = 0,
        plan_root: str | Path,
        manifest_sha256: str,
        arm: str = "M1",
    ) -> None:
        if type(arm) is not str or arm not in ("M0", "M1"):
            raise ValueError("unknown fixed plan arm")
        if not isinstance(catalog, ExactWindowLocalCatalog):
            raise TypeError("fixed plan requires the native ExactWindowLocalCatalog")
        super().__init__(catalog, rank=rank, world_size=world_size, b_stream=b_stream, active_ga=active_ga, seed=seed)
        self.manifest_sha256, self.arm = _sha256(manifest_sha256), arm
        root = Path(plan_root)
        manifest = _json(_verified(root / "PLAN_MANIFEST.json", self.manifest_sha256))
        if manifest.get("schema") != "m1_sr_offline_plan_candidate_v0" or manifest.get("columns") != _COLUMNS:
            raise ValueError("unrecognized fixed batch plan schema or column order")
        geom = manifest["geometry"]
        if type(geom) is not dict or type(geom.get("steps")) is not int or geom["steps"] < 1:
            raise ValueError("positive fixed plan horizon required")
        self.horizon = geom["steps"]
        if not _exact(
            geom,
            {
                "steps": self.horizon,
                "world_size": world_size,
                "b_stream": b_stream,
                "ga": active_ga,
                "native_planner_seed": seed,
                "tbptt": catalog.ttt_tbptt_steps,
            },
        ):
            raise ValueError("fixed plan geometry or seed mismatch")
        _check_catalog(
            catalog,
            _json(_verified(root / "CATALOG.json", manifest["catalog_sha256"])),
            manifest["identities"],
            world_size,
        )
        stats = manifest[arm]
        self.target_effective_consumers = stats["valid_consumers"]
        ranks = {str(r) for r in range(world_size)}
        rank_limits = stats["rank_valid_consumers"]
        requests = self.horizon * active_ga * b_stream
        capacity = requests * catalog.ttt_tbptt_steps
        if (
            type(rank_limits) is not dict
            or set(rank_limits) != ranks
            or any(type(n) is not int or not requests <= n <= capacity for n in rank_limits.values())
            or not _exact(self.target_effective_consumers, sum(rank_limits.values()))
            or not _exact(stats["padding"], world_size * capacity - self.target_effective_consumers)
            or not _exact(stats["segment_requests"], world_size * requests)
        ):
            raise ValueError("fixed plan request or valid-consumer totals mismatch")
        digests = stats["plan_sha256s"]
        if type(digests) is not dict or set(digests) != {f"{arm}_rank{r}.jsonl.gz" for r in ranks}:
            raise ValueError("fixed plan rank file roster mismatch")
        name = f"{arm}_rank{rank}.jsonl.gz"
        payload = _verified(root / name, digests[name])
        # The single non-UID tag makes these frontiers unambiguous across plans,
        # arms, ranks and legacy planners. Epoch is the completed transaction count.
        self._tag = (f"{self.mode}:{self.manifest_sha256}:{arm}:{rank}",)
        self._initial = ExactWindowCatalogFrontier(
            0, self._tag, tuple(ExactWindowSlotFrontier() for _ in range(b_stream))
        )
        with gzip.GzipFile(fileobj=io.BytesIO(payload), mode="rb") as stream:
            self._plans = self._decode_rank(stream, stats)

    def _decode_rank(self, stream, stats) -> tuple[ExactWindowGroupedPlan, ...]:
        slots = list(self._initial.slots)
        task_valid = Counter()

        # M1 occurrence numbers count rank-local task cycles; M0 stores its
        # native rank-wide binding epoch. Every source is used once per cycle.
        def pool_key(ep):
            return ep.task_class if self.arm == "M1" else None

        pool_sizes = Counter(pool_key(ep) for ep in self.episodes)
        cycle = dict.fromkeys(pool_sizes, 0)
        assigned = {key: set() for key in pool_sizes}
        plans = []
        for step, line in enumerate(stream, 1):
            record = _json(line)
            if step > self.horizon or set(record) != {"step", "members"} or not _exact(record["step"], step):
                raise ValueError(f"fixed plan step mismatch at {step}")
            members = record["members"]
            if type(members) is not list or len(members) != self.active_ga:
                raise ValueError(f"fixed plan GA mismatch at step {step}")
            used = set()
            transaction = []
            for member in members:
                if type(member) is not list or len(member) != self.b_stream:
                    raise ValueError(f"fixed plan slot count mismatch at step {step}")
                requests = []
                for local_slot, row in enumerate(member):
                    slot = slots[local_slot]
                    request = self._decode_request(row, local_slot, slot)
                    uid = request.episode.uid
                    cursor = request.identity.cursor
                    occurrence = request.binding_epoch
                    if slot.uid is None:
                        if cursor != 0 or uid in used or any(s.uid == uid for s in slots):
                            raise ValueError(f"illegal fixed plan source binding at step {step}: {uid}")
                        key = pool_key(request.episode)
                        if occurrence != cycle[key]:
                            if occurrence != cycle[key] + 1 or len(assigned[key]) != pool_sizes[key]:
                                raise ValueError(f"invalid occurrence cycle for {uid}")
                            cycle[key] = occurrence
                            assigned[key].clear()
                        if uid in assigned[key]:
                            raise ValueError(f"duplicate source in occurrence cycle: {uid}")
                        assigned[key].add(uid)
                    elif (uid, occurrence, cursor) != (slot.uid, slot.binding_epoch, slot.cursor):
                        raise ValueError(f"fixed plan breaks active Local continuity at step {step}: {uid}")
                    used.add(uid)
                    next_id = slot.next_segment_id + 1
                    slots[local_slot] = (
                        ExactWindowSlotFrontier(next_segment_id=next_id)
                        if request.identity.training_stream_end
                        else ExactWindowSlotFrontier(uid, occurrence, cursor + 1, next_id)
                    )
                    requests.append(request)
                    task_valid[request.episode.task_class] += request.valid_count
                transaction.append(tuple(requests))
            plans.append(
                ExactWindowGroupedPlan(
                    tuple(transaction),
                    ExactWindowCatalogFrontier(step, self._tag, tuple(slots)),
                    tuple(sum(req.valid_count for req in member) for member in transaction),
                )
            )
        rank = str(self.rank)
        active_end = [None if s.uid is None else [s.uid, s.binding_epoch, s.cursor] for s in slots]
        if (
            len(plans) != self.horizon
            or sum(task_valid.values()) != stats["rank_valid_consumers"][rank]
            or not _exact(stats["rank_task_consumers"][rank], dict(task_valid))
            or not _exact(stats["active_at_end"][rank], active_end)
        ):
            raise ValueError("fixed rank plan incomplete or final frontier / valid consumers mismatch")
        return tuple(plans)

    def _decode_request(self, row, local_slot, slot) -> ExactWindowSegmentRequest:
        if type(row) is not list or len(row) != len(_COLUMNS):
            raise ValueError("expected seven ordered fixed request fields")
        slot_id, uid, occurrence, cursor, segment_id, valid, terminal = row
        if (
            type(uid) is not str
            or uid not in self.by_uid
            or any(type(v) is not int for v in (slot_id, occurrence, cursor, segment_id, valid, terminal))
        ):
            raise ValueError("invalid fixed request field type or foreign source UID")
        ep = self.by_uid[uid]
        t = self.catalog.ttt_tbptt_steps
        if (
            slot_id != self.rank * self.b_stream + local_slot
            or segment_id != slot.next_segment_id
            or occurrence < 0
            or not 0 <= cursor < ep.segment_count
            or valid != min(t, ep.window_count - cursor * t)
            or terminal != int(cursor == ep.segment_count - 1)
        ):
            raise ValueError("fixed request slot, occurrence, cursor, segment, valid count or terminal mismatch")
        return ExactWindowSegmentRequest(
            ep,
            SegmentIdentity(slot_id, uid, ep.task_class, cursor, segment_id, ep.source_digest, bool(terminal)),
            occurrence,
            valid,
        )

    def initial_frontier(self) -> ExactWindowCatalogFrontier:
        return self._initial

    def _check_step(self, step):
        if type(step) is not int or not 0 <= step <= self.horizon:
            raise ValueError("committed step outside fixed plan horizon")

    def committed_steps(self, frontier: ExactWindowCatalogFrontier) -> int:
        if type(frontier) is not ExactWindowCatalogFrontier:
            raise ValueError("fixed plan requires an exact native frontier")
        step = frontier.epoch
        self._check_step(step)
        expected = self._plans[step - 1].candidate_frontier if step else self._initial
        if not _exact(frontier, expected):
            raise ValueError("fixed frontier differs from the sealed prefix")
        return step

    def validate_frontier(self, frontier: ExactWindowCatalogFrontier) -> None:
        self.committed_steps(frontier)

    def plan_window(self, frontier: ExactWindowCatalogFrontier) -> ExactWindowGroupedPlan:
        step = self.committed_steps(frontier)
        if step == self.horizon:
            raise ValueError("fixed plan horizon exhausted")
        return self._plans[step]

    def expected_last_identities(self, committed_steps: int) -> tuple[SegmentIdentity, ...]:
        self._check_step(committed_steps)
        if not committed_steps:
            return ()
        return tuple(r.identity for r in self._plans[committed_steps - 1].members[-1])

    def validate_committed(
        self, frontier: ExactWindowCatalogFrontier, *, committed_steps: int, scheduler: dict
    ) -> None:
        self._check_step(committed_steps)
        if self.committed_steps(frontier) != committed_steps:
            raise ValueError("optimizer iteration does not match the fixed frontier")
        expected = {i.slot_id: i for i in self.expected_last_identities(committed_steps)}
        if not _exact(scheduler, expected):
            raise ValueError("committed scheduler differs from the sealed last request identities")
