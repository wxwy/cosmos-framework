# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU integration of the sealed rank reader with the native grouped transaction."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import sys
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.generator.mot.g2_contracts import g2_run_recipe_identity
from cosmos_framework.model.generator.mot.local_memory_grouped_window import GroupedLocalMemoryWindow
from cosmos_framework.model.generator.mot.robocasa_exact_window_local import (
    ExactWindowLocalCatalog,
    ExactWindowRankPlanner,
    ExactWindowSegmentProducer,
)
from cosmos_framework.model.generator.mot.robocasa_exact_window_local_test import _setup
from cosmos_framework.trainer import local_memory_grouped as grouped
from cosmos_framework.trainer.g2_training_test import plan_fixture
from cosmos_framework.trainer.local_memory_grouped_resume import (
    restore_grouped_local_state,
    snapshot_grouped_local_state,
)
from cosmos_framework.trainer.local_memory_grouped_test import _Hooks, _Model
from examples import psm_wma_robocasa_corrected_phase5 as phase5
from examples.psm_wma_robocasa_g2_recipe import G2FixedBatchRunRecipe, G2RunRecipe
from examples.psm_wma_robocasa_g2_recipe_test import run_recipe_fixture


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _write(path, value):
    raw = _json(value)
    path.write_bytes(raw)
    return _sha(raw)


def _spec(directory, digest):
    pins = {"arm": "M1", "manifest_sha256": digest}
    return {**pins, "path": str(directory), "identity": _sha(_json(pins))}


@pytest.fixture
def fixed_reader(monkeypatch):
    module_name = "cosmos_framework.model.generator.mot.robocasa_fixed_batch_plan"
    source = os.environ.get("M1_P0_SOURCE")
    if source is None:
        return importlib.import_module(module_name)
    module_spec = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(module_spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    module_spec.loader.exec_module(module)
    return module


@pytest.fixture
def native_plan(tmp_path, fixed_reader):
    # Two native optimizer transactions continue one live source. The final
    # row is intentionally nonterminal: the fixed horizon may have a Local tail.
    raw, _, old, _ = _setup((9, 9), t=2)
    raw.catalog.manifest_sha256, raw.catalog.corpus_digest = "1" * 64, "2" * 64
    raw.source_reader.source_binding_digest = "3" * 64
    catalog = ExactWindowLocalCatalog(old.wrapped_sft, ttt_tbptt_steps=2)
    identities = {
        "cache_manifest_sha256": catalog.manifest_digest,
        "cache_corpus_digest": catalog.cache_corpus_digest,
        "source_binding_digest": catalog.source_binding_digest,
    }
    episode = catalog.episodes[0]
    root = tmp_path / "plan"
    root.mkdir()
    catalog_sha = _write(root / "CATALOG.json", {
        "identities": identities,
        "episodes": [
            {
                "uid": row.uid, "task": row.task_class, "task_slug": row.key.task_slug,
                "episode_index": row.key.episode_index, "flat_start": row.flat_start,
                "window_count": row.window_count, "segment_count": row.segment_count,
                "source_digest": row.source_digest, "joint_sha256": "4" * 64, "rank": 0,
            } for row in catalog.episodes
        ],
    })
    rows = [
        {"step": step, "members": [
            [[0, episode.uid, 0, cursor, cursor, 2, 0]]
            for cursor in (2 * (step - 1), 2 * (step - 1) + 1)
        ]}
        for step in (1, 2)
    ]
    rank_name = "M1_rank0.jsonl.gz"
    rank_bytes = gzip.compress(b"".join(_json(row) + b"\n" for row in rows), mtime=0)
    (root / rank_name).write_bytes(rank_bytes)
    manifest = {
        "schema": "m1_sr_offline_plan_candidate_v0",
        "columns": ["slot", "uid", "occurrence_index", "cursor", "segment_id", "valid_count", "terminal"],
        "geometry": {
            "steps": 2, "world_size": 1, "b_stream": 1, "ga": 2, "native_planner_seed": 0, "tbptt": 2,
        },
        "catalog_sha256": catalog_sha, "identities": identities,
        "M1": {
            "active_at_end": {"0": [[episode.uid, 0, 4]]}, "padding": 0,
            "plan_sha256s": {rank_name: _sha(rank_bytes)},
            "rank_task_consumers": {"0": {episode.task_class: 8}},
            "rank_valid_consumers": {"0": 8}, "segment_requests": 4, "valid_consumers": 8,
        },
    }
    digest = _write(root / "PLAN_MANIFEST.json", manifest)
    base = run_recipe_fixture(tmp_path)
    train = replace(plan_fixture(a=0, b=2, target=8), text_recipe_identity=base.text.identity, grad_accum_steps=2)
    recipe_path = tmp_path / "recipe.json"
    _write(recipe_path, {**asdict(base), "training": asdict(train), "fixed_batch_plan": _spec(root, digest)})
    recipe = G2RunRecipe.open(recipe_path)
    args = SimpleNamespace(world_size=1, b=1, ga=2, max_iter=2)
    return SimpleNamespace(
        catalog=catalog, recipe=recipe, args=args, root=root, rank_name=rank_name,
        planner=phase5._rank_planner(catalog, args, recipe, rank=0),
    )


def test_legacy_recipe_serialization_identity_and_planner_default(tmp_path, monkeypatch):
    recipe = run_recipe_fixture(tmp_path)
    path = tmp_path / "legacy_recipe.json"
    body = asdict(recipe)
    assert "fixed_batch_plan" not in body
    raw_identity = g2_run_recipe_identity({k: v for k, v in body.items() if k != "init_mode"})
    _write(path, body)
    loaded = G2RunRecipe.open(path)
    assert type(loaded) is G2RunRecipe and _json(asdict(loaded)) == _json(body)
    assert loaded.identity == recipe.identity == raw_identity
    monkeypatch.setattr(phase5, "ExactWindowRankPlanner", ExactWindowRankPlanner, raising=False)
    _, _, catalog, _ = _setup((9, 9), t=2)
    args = SimpleNamespace(world_size=1, b=1, ga=2)
    actual = phase5._rank_planner(catalog, args, loaded, rank=0)
    expected = ExactWindowRankPlanner(catalog, rank=0, world_size=1, b_stream=1, active_ga=2)
    assert type(actual) is ExactWindowRankPlanner
    assert actual.plan_window(actual.initial_frontier()) == expected.plan_window(expected.initial_frontier())


@pytest.mark.parametrize("fault", ["arm", "identity", "manifest", "relative_path", "extra", "null"])
def test_invalid_fixed_recipe_refused(tmp_path, fault):
    recipe = run_recipe_fixture(tmp_path)
    spec = _spec(tmp_path, "a" * 64)
    if fault == "null":
        spec = None
    else:
        key, value = {
            "arm": ("arm", "M0"), "identity": ("identity", "b" * 64),
            "manifest": ("manifest_sha256", "bad"), "relative_path": ("path", "relative"),
            "extra": ("unexpected", False),
        }[fault]
        spec[key] = value
    path = tmp_path / "invalid.json"
    _write(path, {**asdict(recipe), "fixed_batch_plan": spec})
    with pytest.raises(ValueError, match="fixed_batch_plan"):
        G2RunRecipe.open(path)


def test_native_entry_checks_actual_seal_horizon_and_exact_consumers(native_plan):
    item = native_plan
    assert type(item.recipe) is G2FixedBatchRunRecipe
    assert item.planner.horizon == item.recipe.training.total_steps == 2
    assert item.planner.target_effective_consumers == item.recipe.training.target_effective_consumers == 8
    assert asdict(item.recipe)["fixed_batch_plan"]["identity"] == item.recipe.fixed_batch_plan.identity
    wrong_training = replace(item.recipe.training, target_effective_consumers=7)
    with pytest.raises(ValueError, match="target_effective_consumers"):
        phase5._rank_planner(item.catalog, item.args, replace(item.recipe, training=wrong_training), rank=0)
    with pytest.raises(ValueError, match="horizon"):
        phase5._rank_planner(item.catalog, SimpleNamespace(world_size=1, b=1, ga=2, max_iter=1), item.recipe, rank=0)
    with pytest.raises(ValueError, match="geometry"):
        phase5._rank_planner(item.catalog, SimpleNamespace(world_size=1, b=1, ga=1, max_iter=2), item.recipe, rank=0)
    rank_file = item.root / item.rank_name
    rank_file.write_bytes(rank_file.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        phase5._rank_planner(item.catalog, item.args, item.recipe, rank=0)
    manifest = item.root / "PLAN_MANIFEST.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="PLAN_MANIFEST.json"):
        phase5._rank_planner(item.catalog, item.args, item.recipe, rank=0)


def test_all_rank_preflight_checks_the_local_rank_and_recipe_identity(monkeypatch):
    calls = []
    report = {
        "fixed_batch_plan": {"arm": "M1"}, "g2_recipe_identity": "actual",
        "training_identity": {"g2_recipe_identity": "actual"}, "config_digest": "digest",
    }

    def preflight(args, *, fixed_rank):
        calls.append(fixed_rank)
        return report, SimpleNamespace(validate=lambda: None, freeze=lambda: None), None, None

    def gather(out, value):
        out[:] = [value] * len(out)

    monkeypatch.setattr(phase5, "torch", SimpleNamespace(distributed=SimpleNamespace(all_gather_object=gather)), raising=False)
    monkeypatch.setattr(phase5, "preflight", preflight)
    monkeypatch.setenv("RANK", "1")
    args = SimpleNamespace(world_size=2, phase="fresh", job_name="r2_g2_fixed_cpu_fixture")
    assert phase5._agree_preflight(args, fixed_recipe_identity="actual")[0] == report
    report["training_identity"]["g2_recipe_identity"] = "changed"
    with pytest.raises(RuntimeError, match="recipe changed"):
        phase5._agree_preflight(args, fixed_recipe_identity="actual")
    assert calls == [1, 1]


def _trainer(item, monkeypatch, *, full_prefetch=False):
    trainer = object.__new__(grouped.GroupedLocalMemoryTrainer)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(grad_accum_iter=2, distributed_parallelism="fsdp"))
    trainer.callbacks = _Hooks()
    trainer.training_timer = lambda name: nullcontext()
    producer = ExactWindowSegmentProducer(
        item.catalog, config_digest="config",
        transform_rng_mode="consumer_keyed_v1" if full_prefetch else "legacy_global",
    )
    trainer.bind_grouped_stream(
        item.planner, producer, config_digest="config",
        num_workers=1 if full_prefetch else 0, full_segment_prefetch=full_prefetch,
    )
    monkeypatch.setattr(grouped, "collate_grouped_native_batch", lambda items: {"count": len(items)})
    model = _Model(t=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return trainer, (model, optimizer, scheduler, scaler)


def _step(trainer, native, iteration):
    _, _, member = trainer.training_step(*native, {}, iteration, 0)
    assert member == 1
    _, _, member = trainer.training_step(*native, {}, iteration, member)
    assert member == 0


@pytest.mark.parametrize("route", ["full_segment", "spawn_boundary"])
def test_final_optimizer_step_never_previews_after_sealed_horizon(native_plan, monkeypatch, route):
    trainer, native = _trainer(native_plan, monkeypatch, full_prefetch=route == "full_segment")
    planner = native_plan.planner
    real_plan = planner.plan_window
    plan_reads = []
    preview_flags = []

    def recorded(frontier):
        plan_reads.append(planner.committed_steps(frontier))
        return real_plan(frontier)

    monkeypatch.setattr(planner, "plan_window", recorded)
    if route == "spawn_boundary":
        def begin(plan, *, preview_next):
            preview_flags.append(preview_next)
            if preview_next:
                planner.plan_window(plan.candidate_frontier)

        trainer._grouped_spawn_loader = SimpleNamespace(
            begin=begin, materialize=trainer._grouped_producer.produce, finish=dict, close=lambda: None,
        )
        # The placement-specific Spawn stop is absent here so the assertion
        # exercises the sealed plan horizon guard at the native call site.

    try:
        _step(trainer, native, 0)
        _step(trainer, native, 1)
        window = trainer._grouped_window
        assert plan_reads == [0, 1, 1]
        assert planner.committed_steps(window.live.frontier) == trainer._grouped_completed_iteration == 2
        assert window.live.frontier.slots[0].cursor == 4
        assert window.live.sidecar.snapshot()
        assert not torch.cuda.is_initialized()
        if route == "spawn_boundary":
            assert preview_flags == [True, False]
        else:
            assert trainer._grouped_prefetcher._pending is None
    finally:
        if trainer._grouped_prefetcher is not None:
            trainer._grouped_prefetcher.close()


def test_grouped_snapshot_exact_resume_and_transaction_abort(native_plan, monkeypatch):
    trainer, native = _trainer(native_plan, monkeypatch)
    _step(trainer, native, 0)
    window = trainer._grouped_window
    planner = native_plan.planner
    snapshot = snapshot_grouped_local_state(window, iteration=1, config_digest="config")
    assert snapshot["fixed_batch_plan"] == {
        "mode": planner.mode, "manifest_sha256": planner.manifest_sha256, "arm": "M1",
    }
    with pytest.raises(ValueError):
        snapshot_grouped_local_state(window, iteration=2, config_digest="config")

    resumed = GroupedLocalMemoryWindow(_Model(t=2), planner)
    before = resumed.live
    for damage in ("arm", "manifest", "frontier", "scheduler", "iteration", "sidecar", "missing_pin"):
        invalid = deepcopy(snapshot)
        if damage == "arm":
            invalid["fixed_batch_plan"]["arm"] = "M0"
        elif damage == "manifest":
            invalid["fixed_batch_plan"]["manifest_sha256"] = "f" * 64
        elif damage == "frontier":
            invalid["frontier"] = replace(snapshot["frontier"], assigned_in_epoch=("foreign",))
        elif damage == "scheduler":
            invalid["scheduler"][0] = replace(snapshot["scheduler"][0], segment_id=77)
        elif damage == "iteration":
            invalid["iteration"] = 2
        elif damage == "missing_pin":
            invalid.pop("fixed_batch_plan")
        else:
            invalid["sidecar"].pop(0)
        with pytest.raises(ValueError):
            restore_grouped_local_state(resumed, invalid, iteration=1, config_digest="config")
        assert resumed.live is before

    restore_grouped_local_state(resumed, snapshot, iteration=1, config_digest="config")
    assert resumed.live.frontier == snapshot["frontier"]
    assert resumed.live.scheduler._committed == snapshot["scheduler"]
    assert resumed.begin() == planner.plan_window(snapshot["frontier"])
    resumed.abort()

    committed = window.live
    _, _, member = trainer.training_step(*native, {}, 1, 0)
    assert member == 1 and window.live is committed
    monkeypatch.setattr(grouped.GroupedLocalMemoryTrainer, "_optimizer_step_success", staticmethod(lambda *_: False))
    with pytest.raises(RuntimeError, match="optimizer 未执行成功"):
        trainer.training_step(*native, {}, 1, member)
    assert window.plan is None and window.live is committed
    assert trainer._grouped_completed_iteration == 1
