# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Fixed transactions, original catalog capabilities and exact same-job resume."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.data.generator.action.datasets.action_sft_dataset import ActionSFTDataset
from cosmos_framework.model.generator.mot.robocasa_exact_window_local import (
    ExactWindowLocalCatalog,
    ExactWindowRankPlanner,
    ExactWindowSegmentProducer,
)
from cosmos_framework.model.generator.mot.robocasa_exact_window_local_test import _FakeRaw, _Transform
from cosmos_framework.model.generator.mot.robocasa_fixed_batch_plan import FixedBatchPlanRankPlanner


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, obj):
    raw = json.dumps(obj, sort_keys=True).encode()
    path.write_bytes(raw)
    return sha(raw)


def save_rank(pkg, arm, records):
    raw = b"".join(json.dumps(r).encode() + b"\n" for r in records)
    data = gzip.compress(raw, mtime=0)
    name = f"{arm}_rank0.jsonl.gz"
    (pkg / name).write_bytes(data)
    return {name: sha(data)}


@pytest.fixture
def job(tmp_path):
    # Four train sources plus a real fifth catalog key explicitly held out as validation.
    raw = _FakeRaw((3, 2, 5, 4, 3))
    raw.catalog.corpus_digest = "a" * 64
    raw.catalog.manifest_sha256 = "b" * 64
    raw.source_reader.source_binding_digest = "c" * 64
    keys = tuple((rec.key.task_class, rec.key.episode_index) for rec in raw.records)
    provider = SimpleNamespace(
        identity="d" * 64,
        split_identity="e" * 64,
        snapshot_identity="f" * 64,
        train_episode_keys=frozenset(keys[:4]),
        val_episode_keys=frozenset(keys[4:]),
        data=SimpleNamespace(rows={k: {"joint_sha256": sha(str(k).encode())} for k in keys}),
    )
    raw.g2_adapter = SimpleNamespace(provider=provider)
    catalog = ExactWindowLocalCatalog(
        ActionSFTDataset(raw, _Transform(), resolution=None),
        ttt_tbptt_steps=2,
        allowed_episode_keys=provider.train_episode_keys,
    )
    ids = dict(
        cache_corpus_digest=raw.catalog.corpus_digest,
        cache_manifest_sha256=raw.catalog.manifest_sha256,
        source_binding_digest=raw.source_reader.source_binding_digest,
        data_identity=provider.identity,
        split_identity=provider.split_identity,
        snapshot_identity=provider.snapshot_identity,
        receipt_sha256="1" * 64,
        g1_receipt_sha256="2" * 64,
        planner_sha256=sha(Path(__file__).with_name("robocasa_exact_window_local.py").read_bytes()),
        segment_identity_sha256=sha(Path(__file__).with_name("local_memory_segment.py").read_bytes()),
    )
    catalog_records = [
        dict(
            uid=e.uid,
            task=e.task_class,
            task_slug=e.key.task_slug,
            episode_index=e.key.episode_index,
            flat_start=e.flat_start,
            window_count=e.window_count,
            segment_count=e.segment_count,
            source_digest=e.source_digest,
            rank=0,
            joint_sha256=provider.data.rows[keys[i]]["joint_sha256"],
        )
        for i, e in enumerate(catalog.episodes)
    ]
    sealed = {"identities": ids, "episodes": catalog_records}
    a, b, c, d = [ep.uid for ep in catalog.episodes]
    rows = [
        {
            "step": 1,
            "members": [[[0, a, 0, 0, 0, 2, 0], [1, b, 0, 0, 0, 2, 1]], [[0, a, 0, 1, 1, 1, 1], [1, c, 0, 0, 1, 2, 0]]],
        },
        {
            "step": 2,
            "members": [[[0, d, 0, 0, 2, 2, 0], [1, c, 0, 1, 2, 2, 0]], [[0, d, 0, 1, 3, 2, 1], [1, c, 0, 2, 3, 1, 1]]],
        },
        {
            "step": 3,
            "members": [[[0, b, 1, 0, 4, 2, 1], [1, a, 1, 0, 4, 2, 0]], [[0, c, 1, 0, 5, 2, 0], [1, a, 1, 1, 5, 1, 1]]],
        },
    ]
    manifest = dict(
        schema="m1_sr_offline_plan_candidate_v0",
        columns=["slot", "uid", "occurrence_index", "cursor", "segment_id", "valid_count", "terminal"],
        geometry=dict(steps=3, world_size=1, b_stream=2, ga=2, tbptt=2, native_planner_seed=0),
        identities=ids,
        catalog_sha256=write(tmp_path / "CATALOG.json", sealed),
    )
    for arm in ("M0", "M1"):
        manifest[arm] = dict(
            plan_sha256s=save_rank(tmp_path, arm, rows),
            valid_consumers=21,
            padding=3,
            segment_requests=12,
            rank_valid_consumers={"0": 21},
            rank_task_consumers={"0": {"Pick Mug": 21}},
            active_at_end={"0": [[c, 1, 1], None]},
        )
    digest = write(tmp_path / "PLAN_MANIFEST.json", manifest)
    return SimpleNamespace(
        root=tmp_path,
        raw=raw,
        catalog=catalog,
        provider=provider,
        rows=rows,
        sealed=sealed,
        manifest=manifest,
        sha=digest,
    )


def planner(job, **overrides):
    kwargs = dict(
        rank=0, world_size=1, b_stream=2, active_ga=2, seed=0, arm="M1", plan_root=job.root, manifest_sha256=job.sha
    )
    return FixedBatchPlanRankPlanner(job.catalog, **(kwargs | overrides))


def reseal(job):
    job.manifest["M1"]["plan_sha256s"] = save_rank(job.root, "M1", job.rows)
    job.manifest["catalog_sha256"] = write(job.root / "CATALOG.json", job.sealed)
    job.sha = write(job.root / "PLAN_MANIFEST.json", job.manifest)


def test_read_only_preview_commit_retry_and_partial_horizon(job):
    p = planner(job)
    assert isinstance(p, ExactWindowRankPlanner) and p.catalog is job.catalog and p.target_effective_consumers == 21
    live = p.initial_frontier()
    p.validate_committed(live, committed_steps=0, scheduler={})
    valid = 0
    for step, recorded in enumerate(job.rows, 1):
        candidate = p.plan_window(live)
        # Abandoned speculative work and duplicate previews leave the committed prefix untouched.
        assert p.plan_window(copy.deepcopy(live)) is candidate
        assert p.committed_steps(live) == step - 1
        valid += candidate.n_window
        for requests, rows in zip(candidate.members, recorded["members"], strict=True):
            for req, (slot, uid, occ, cursor, seg, n, end) in zip(requests, rows, strict=True):
                ep = job.catalog.by_uid[uid]
                assert req.episode is ep and (req.binding_epoch, req.valid_count) == (occ, n)
                i = req.identity
                assert (
                    i.slot_id,
                    i.episode_id,
                    i.category,
                    i.cursor,
                    i.segment_id,
                    i.source_digest,
                    i.training_stream_end,
                ) == (slot, uid, ep.task_class, cursor, seg, ep.source_digest, bool(end))
        live = candidate.candidate_frontier
        expected = tuple(req.identity for req in candidate.members[-1])
        assert p.expected_last_identities(step) == expected
        p.validate_committed(copy.deepcopy(live), committed_steps=step, scheduler={i.slot_id: i for i in expected})
    assert valid == 21 and p.horizon == 3 and not job.raw.calls
    assert live.slots[0].uid == job.catalog.episodes[2].uid and live.slots[0].binding_epoch == 1
    assert live.slots[0].cursor == 1 and live.slots[1].uid is None
    with pytest.raises(ValueError, match="horizon"):
        p.plan_window(live)


def test_repeated_source_offset_and_transform_occurrence(job):
    p = planner(job)
    one = p.plan_window(p.initial_frontier())
    three = p.plan_window(p.plan_window(one.candidate_frontier).candidate_frontier)
    old, again = one.members[0][1], three.members[0][0]
    assert old.episode is again.episode and old.identity.training_stream_end and again.identity.cursor == 0
    assert (old.binding_epoch, again.binding_epoch) == (0, 1)
    producer = ExactWindowSegmentProducer(job.catalog, config_digest="fixed", transform_rng_mode="consumer_keyed_v1")
    first = producer.prepare(old)
    second = producer.prepare(again)
    assert [i for i, _ in first.items] == [i for i, _ in second.items] == [0, 1]
    assert job.raw.calls == [old.episode.flat_start, old.episode.flat_start + 1] * 2
    assert first.request.episode.uid == second.request.episode.uid


@pytest.mark.parametrize(
    "name,value",
    [
        ("rank", True),
        ("rank", 1),
        ("world_size", 2),
        ("world_size", True),
        ("b_stream", 1),
        ("active_ga", 1),
        ("seed", True),
        ("seed", 1),
        ("arm", "other"),
        ("manifest_sha256", "bad"),
        ("manifest_sha256", "0" * 64),
    ],
)
def test_bad_selection(job, name, value):
    with pytest.raises((TypeError, ValueError)):
        planner(job, **{name: value})


@pytest.mark.parametrize("filename", ["M1_rank0.jsonl.gz", "CATALOG.json", "PLAN_MANIFEST.json"])
def test_tampered_bytes_fail_even_when_semantics_are_unchanged(job, filename):
    path = job.root / filename
    path.write_bytes(path.read_bytes() + (gzip.compress(b"") if filename.endswith(".gz") else b" "))
    with pytest.raises(ValueError, match="SHA-256"):
        planner(job)


@pytest.mark.parametrize(
    "field,value",
    [
        (0, True),
        (0, 1),
        (1, []),
        (1, "Pick_Mug/episode_000004"),
        (2, False),
        (2, -1),
        (2, 1),
        (3, 0.0),
        (3, 1),
        (4, True),
        (4, 1),
        (5, True),
        (5, 1),
        (6, False),
        (6, 1),
        (6, 2),
    ],
)
def test_even_resealed_invalid_requests_are_rejected(job, field, value):
    job.rows[0]["members"][0][0][field] = value
    reseal(job)
    with pytest.raises(ValueError):
        planner(job)


@pytest.mark.parametrize(
    "fault",
    [
        "same_live",
        "same_ga",
        "swap_active",
        "active_occurrence",
        "repeat_early",
        "skip_cycle",
        "wrong_step",
        "step_bool",
        "short_member",
        "short_ga",
        "truncated",
        "extra_step",
        "wrong_columns",
        "final_frontier",
        "final_count_bool",
        "rank_total",
        "global_total",
        "padding",
        "catalog_order",
        "flat_index",
        "source_digest",
        "joint_digest",
        "rank_bool",
        "catalog_uid",
        "split",
        "schema",
    ],
)
def test_semantically_corrupt_but_rehashed_plan(job, fault):
    a, b, c, d = [e.uid for e in job.catalog.episodes]
    if fault == "same_live":
        job.rows[0]["members"][0][1] = [1, a, 0, 0, 0, 2, 0]
    elif fault == "same_ga":
        job.rows[0]["members"][1][1] = [1, b, 0, 0, 1, 2, 1]
    elif fault == "swap_active":
        job.rows[1]["members"][0][1] = [1, d, 0, 1, 2, 2, 1]
    elif fault == "active_occurrence":
        job.rows[0]["members"][1][0][2] = 1
    elif fault == "repeat_early":
        job.rows[1]["members"][0][0] = [0, b, 0, 0, 2, 2, 1]
    elif fault == "skip_cycle":
        job.rows[2]["members"][0][0][2] = 2
    elif fault == "wrong_step":
        job.rows[1]["step"] = 1
    elif fault == "step_bool":
        job.rows[0]["step"] = True
    elif fault == "short_member":
        job.rows[0]["members"][1].pop()
    elif fault == "short_ga":
        job.rows[1]["members"].pop()
    elif fault == "truncated":
        job.rows.pop()
    elif fault == "extra_step":
        job.rows.append(dict(step=4, members=job.rows[-1]["members"]))
    elif fault == "wrong_columns":
        job.manifest["columns"].reverse()
    elif fault == "final_frontier":
        job.manifest["M1"]["active_at_end"]["0"][0] = None
    elif fault == "final_count_bool":
        job.manifest["M1"]["active_at_end"]["0"][0][1] = True
    elif fault == "rank_total":
        job.manifest["M1"]["rank_task_consumers"]["0"]["Pick Mug"] = 20
    elif fault == "global_total":
        job.manifest["M1"]["valid_consumers"] = 20
    elif fault == "padding":
        job.manifest["M1"]["padding"] = 0
    elif fault == "catalog_order":
        job.sealed["episodes"].reverse()
    elif fault == "flat_index":
        job.sealed["episodes"][2]["flat_start"] += 1
    elif fault == "source_digest":
        job.sealed["episodes"][1]["source_digest"] = "8" * 64
    elif fault == "joint_digest":
        job.sealed["episodes"][0]["joint_sha256"] = "9" * 64
    elif fault == "rank_bool":
        job.sealed["episodes"][0]["rank"] = False
    elif fault == "catalog_uid":
        job.sealed["episodes"][0]["uid"] = "Pick_Mug/episode_000004"
    elif fault == "split":
        job.provider.train_episode_keys = job.provider.train_episode_keys | job.provider.val_episode_keys
    elif fault == "schema":
        job.manifest["schema"] = "other"
    reseal(job)
    with pytest.raises(ValueError):
        planner(job)


def test_frontier_identity_and_exact_terminal_identity_at_resume(job):
    p = planner(job)
    legacy = ExactWindowRankPlanner(job.catalog, rank=0, world_size=1, b_stream=2, active_ga=2)
    first = p.plan_window(p.initial_frontier())
    live = first.candidate_frontier
    assert p.plan_window(live).candidate_frontier.epoch == 2
    for wrong in (
        legacy.initial_frontier(),
        planner(job, arm="M0").initial_frontier(),
        replace(live, epoch=True),
        replace(live, assigned_in_epoch=("wrong digest/arm/rank",)),
        replace(live, slots=(live.slots[0], replace(live.slots[1], binding_epoch=False))),
        replace(live, slots=(live.slots[0], replace(live.slots[1], cursor=0))),
        replace(live, slots=(live.slots[0], replace(live.slots[1], next_segment_id=1))),
    ):
        with pytest.raises(ValueError):
            p.plan_window(wrong)
    with pytest.raises(ValueError):
        legacy.validate_frontier(live)
    ids = {i.slot_id: i for i in p.expected_last_identities(1)}
    p.validate_committed(live, committed_steps=1, scheduler=ids)
    for wrong in (
        {},
        {False: ids[0], 1: ids[1]},
        {**ids, 0: replace(ids[0], slot_id=False)},
        {**ids, 0: replace(ids[0], training_stream_end=1)},
        {**ids, 0: replace(ids[0], episode_id=job.catalog.episodes[1].uid)},
        {**ids, 1: replace(ids[1], source_digest="9" * 64)},
    ):
        with pytest.raises(ValueError):
            p.validate_committed(live, committed_steps=1, scheduler=wrong)
    for wrong_step in (0, True, -1, 4):
        with pytest.raises(ValueError):
            p.validate_committed(live, committed_steps=wrong_step, scheduler=ids)


def test_duplicate_json_field_rejected(job):
    body = (job.root / "PLAN_MANIFEST.json").read_text()
    (job.root / "PLAN_MANIFEST.json").write_text('{"schema":"ambiguous",' + body[1:])
    with pytest.raises(ValueError, match="duplicate"):
        planner(job, manifest_sha256=sha((job.root / "PLAN_MANIFEST.json").read_bytes()))


def test_native_grouped_abort_retry_resets_repeats_and_keeps_active_local(job):
    from torch import nn

    from cosmos_framework.model.generator.mot.local_memory_grouped_window import GroupedLocalMemoryWindow
    from cosmos_framework.model.generator.mot.local_memory_grouped_window_test import _backward, _Net

    p = planner(job)
    model = nn.Module()
    model.net = _Net(job.catalog.ttt_tbptt_steps)
    runner = GroupedLocalMemoryWindow(model, p)
    producer = ExactWindowSegmentProducer(job.catalog, config_digest="fixed")

    def execute(plan):
        for member in plan.members:

            def loss(payloads, prefixes, positions):
                for (slot, index), prefix in zip(positions, prefixes, strict=True):
                    assert (prefix is None) == (member[slot].identity.cursor == 0 and index == 0)
                return model.net.moe_gen

            runner.run_member(tuple(producer.produce(req) for req in member), loss, _backward)

    original = runner.live
    first = runner.begin()
    execute(first)
    with pytest.raises(RuntimeError):
        runner.finish(lambda: False)
    assert runner.live is original and not runner.live.scheduler._committed and not runner.live.sidecar.snapshot()
    for step in range(1, p.horizon + 1):
        window = runner.begin()
        if step == 1:
            assert window is first
        execute(window)
        runner.finish(lambda: True)
        p.validate_committed(runner.live.frontier, committed_steps=step, scheduler=runner.live.scheduler._committed)
        assert {i.slot_id for i, _, _ in runner.live.sidecar.snapshot()} == {
            i for i, slot in enumerate(runner.live.frontier.slots) if slot.uid is not None
        }
    assert len(runner.live.sidecar.snapshot()) == 1
    with pytest.raises(ValueError, match="horizon"):
        runner.begin()
