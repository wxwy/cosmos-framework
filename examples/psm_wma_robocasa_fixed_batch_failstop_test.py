# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Focused CPU checks for fixed-plan Trainer fail-stop and fresh resume."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.checkpoint.dcp import _DataloaderWrapper
from cosmos_framework.model.generator.mot.robocasa_exact_window_local import ExactWindowRankPlanner
from cosmos_framework.trainer import local_memory_grouped as grouped
from cosmos_framework.trainer.g2_training_test import equal_tree
from examples.psm_wma_robocasa_fixed_batch_training_test import _trainer
from examples.psm_wma_robocasa_fixed_batch_training_test import fixed_reader, native_plan  # noqa: F401


def _raise(error):
    def fail(*args, **kwargs):
        raise error

    return fail


def _assert_unusable(trainer, native, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A failed Trainer reached a training side effect")

    with monkeypatch.context() as blocked:
        blocked.setattr(trainer._grouped_planner, "plan_window", unexpected)
        blocked.setattr(trainer._grouped_producer, "produce", unexpected)
        blocked.setattr(trainer._grouped_producer, "prepare", unexpected)
        blocked.setattr(native[0], "training_step", unexpected)
        blocked.setattr(native[1], "step", unexpected)
        blocked.setattr(native[2], "step", unexpected)
        blocked.setattr(grouped, "require_dcp_grouped_resume_component", unexpected)
        window = getattr(trainer, "_grouped_window", None)
        live = window.live if window is not None else None
        for _ in range(2):
            with pytest.raises(RuntimeError, match="fresh process.*last complete same-job checkpoint"):
                trainer.training_step(*native, {}, 0, 0)
            with pytest.raises(RuntimeError, match="fresh process.*last complete same-job checkpoint"):
                trainer.train(native[0], None, None)
        if window is not None:
            assert window.live is live


@pytest.mark.parametrize(
    "fault",
    ["ga0_preview", "ga0_interrupt", "mid_ga_payload", "optimizer_skip", "after_optimizer", "cleanup_failure"],
)
def test_fixed_failure_permanently_rejects_both_native_entries(native_plan, monkeypatch, fault):
    trainer, native = _trainer(native_plan, monkeypatch)
    model, _, scheduler, _ = native
    before = model.net.moe_gen.detach().clone()
    member = 0
    if fault in {"mid_ga_payload", "optimizer_skip", "after_optimizer"}:
        _, _, member = trainer.training_step(*native, {}, 0, 0)
        assert member == 1
        assert model.net.moe_gen.grad is not None

    failure = KeyboardInterrupt("training interrupted") if fault == "ga0_interrupt" else ValueError("injected failure")
    if fault in {"ga0_preview", "ga0_interrupt"}:
        monkeypatch.setattr(native_plan.planner, "plan_window", _raise(failure))
    elif fault == "mid_ga_payload":
        monkeypatch.setattr(trainer._grouped_producer, "produce", _raise(failure))
    elif fault == "optimizer_skip":
        monkeypatch.setattr(trainer, "_optimizer_step_success", lambda *_: False)
    elif fault == "after_optimizer":
        monkeypatch.setattr(trainer.callbacks, "on_before_zero_grad", _raise(failure))
    else:
        payload_error = failure
        failure = OSError("cleanup failed")
        monkeypatch.setattr(trainer._grouped_producer, "prepare", _raise(payload_error))
        monkeypatch.setattr(
            trainer, "_grouped_prefetcher", SimpleNamespace(reset_iteration=lambda: None, abort=_raise(failure))
        )

    if fault == "optimizer_skip":
        with pytest.raises(RuntimeError, match="optimizer 未执行成功"):
            trainer.training_step(*native, {}, 0, member)
    else:
        with pytest.raises(type(failure)) as caught:
            trainer.training_step(*native, {}, 0, member)
        assert caught.value is failure
        if fault == "cleanup_failure":
            assert caught.value.__context__ is payload_error

    if fault == "after_optimizer":
        assert scheduler.last_epoch == 1
        assert not torch.equal(model.net.moe_gen, before)
    else:
        assert scheduler.last_epoch == 0
        assert torch.equal(model.net.moe_gen, before)
    _assert_unusable(trainer, native, monkeypatch)


def test_native_loop_failure_preserves_cleanup_and_rejects_reentry(native_plan, monkeypatch):
    trainer, native = _trainer(native_plan, monkeypatch)
    trainer.config.trainer.save_zero_checkpoint = False
    trainer.config.checkpoint = SimpleNamespace(strict_resume=True)
    trainer.checkpointer = SimpleNamespace(keys_to_resume_during_load=lambda: ([], None))
    closed = []
    monkeypatch.setattr(trainer, "_grouped_prefetcher", SimpleNamespace(close=lambda: closed.append(True)))
    failure = ValueError("native loop failed")
    monkeypatch.setattr(grouped.ImaginaireTrainer, "train", _raise(failure))

    with pytest.raises(ValueError) as caught:
        trainer.train(native[0], None, None)
    assert caught.value is failure
    assert closed == [True]
    _assert_unusable(trainer, native, monkeypatch)


def _step(trainer, native, iteration):
    _, first, member = trainer.training_step(*native, {}, iteration, 0)
    assert member == 1
    _, second, member = trainer.training_step(*native, {}, iteration, member)
    assert member == 0
    return first.detach().clone(), second.detach().clone()


def test_legacy_early_failure_keeps_prior_reentry_behavior(native_plan, monkeypatch):
    planner = ExactWindowRankPlanner(native_plan.catalog, rank=0, world_size=1, b_stream=1, active_ga=2)
    trainer, native = _trainer(SimpleNamespace(catalog=native_plan.catalog, planner=planner), monkeypatch)
    failure = ValueError("legacy planner failed")
    with monkeypatch.context() as injection:
        injection.setattr(planner, "plan_window", _raise(failure))
        with pytest.raises(ValueError) as caught:
            trainer.training_step(*native, {}, 0, 0)
        assert caught.value is failure
    _step(trainer, native, 0)
    assert trainer._grouped_completed_iteration == 1


def _rng():
    return torch.get_rng_state(), np.random.get_state(), random.getstate()


def _restore_rng(state):
    torch.set_rng_state(state[0])
    np.random.set_state(state[1])
    random.setstate(state[2])


def _resume_fixture(native_plan, monkeypatch):
    trainer, (model, optimizer, scheduler, scaler) = _trainer(native_plan, monkeypatch)
    optimizer.param_groups[0]["momentum"] = 0.9
    native_forward = model.training_step

    def with_rng(*args, **kwargs):
        output, loss = native_forward(*args, **kwargs)
        return output, loss * (1 + torch.rand(()) + np.random.random() + random.random())

    monkeypatch.setattr(model, "training_step", with_rng)
    return trainer, (model, optimizer, scheduler, scaler), _DataloaderWrapper(trainer.callbacks)


def _checkpoint(native, dataloader, iteration):
    return {
        "iteration": iteration,
        "model": native[0].state_dict(),
        "optim": native[1].state_dict(),
        "scheduler": native[2].state_dict(),
        "trainer": {"scaler": native[3].state_dict(), "rng": _rng()},
        "dataloader": dataloader.state_dict(),
    }


def test_fresh_trainer_from_complete_checkpoint_matches_uninterrupted(native_plan, monkeypatch, tmp_path):
    previous_rng = _rng()
    try:
        trainer, native, dataloader = _resume_fixture(native_plan, monkeypatch)
        _step(trainer, native, 0)
        path = tmp_path / "complete_cpu_checkpoint.pt"
        torch.save(_checkpoint(native, dataloader, iteration=1), path)
        expected_losses = _step(trainer, native, 1)
        expected = _checkpoint(native, dataloader, iteration=2)

        fresh, restored, restored_dataloader = _resume_fixture(native_plan, monkeypatch)
        checkpoint = torch.load(path, weights_only=False)
        assert checkpoint["optim"]["state"]
        restored[0].load_state_dict(checkpoint["model"], strict=True)
        restored[1].load_state_dict(checkpoint["optim"])
        restored[2].load_state_dict(checkpoint["scheduler"])
        restored[3].load_state_dict(checkpoint["trainer"]["scaler"])
        restored_dataloader.load_state_dict(checkpoint["dataloader"])
        fresh._resume_required = True
        _restore_rng(checkpoint["trainer"]["rng"])
        equal_tree(_step(fresh, restored, checkpoint["iteration"]), expected_losses)
        equal_tree(_checkpoint(restored, restored_dataloader, iteration=2), expected)
        assert fresh._grouped_completed_iteration == 2
        assert not torch.cuda.is_initialized()
    finally:
        _restore_rng(previous_rng)
