"""Exercise native rollout cleanup with CPU doubles at the external boundaries."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from cosmos_framework.simulation.robocasa import closed_loop_eval as native


def runner(monkeypatch, *, failure=None, reset_failure=None, media_failure=None, env_failure=None):
    client = Mock()
    client.end.return_value = "abandoned-session"
    cleanup = Mock(side_effect=reset_failure)
    video = Mock(side_effect=media_failure)
    env = Mock()
    env.reset.side_effect = env_failure
    env.reset.return_value = {}
    env.get_ep_meta.return_value = {"lang": "synthetic"}
    predict = Mock(side_effect=failure if failure is not None else AssertionError("unexpected prediction"))
    monkeypatch.setattr(native, "get_trace", lambda: None)
    monkeypatch.setattr(native, "compose", lambda _: np.zeros((2, 4, 3), np.uint8))
    monkeypatch.setattr(native, "predict", predict)
    monkeypatch.setattr(native, "save_partial_video", video)
    monkeypatch.setattr(native, "reset_local_memory", cleanup)
    return native.run_policy, env, client, cleanup, video


@pytest.mark.parametrize("failure", [RuntimeError("HTTP 400"), TimeoutError("request timeout")])
def test_rollout_failure_remains_primary_when_reset_also_fails(failure, monkeypatch):
    run, env, client, reset, _ = runner(monkeypatch, failure=failure, reset_failure=RuntimeError("reset failed"))
    witnesses = []
    with pytest.raises(type(failure), match=str(failure)):
        run(
            env,
            server_url="synthetic",
            image_size=256,
            action_horizon=16,
            max_steps=1,
            latch=1,
            timeout=0.1,
            local_memory_client=client,
            on_cleanup=witnesses.append,
        )
    client.end.assert_called_once_with(0)
    reset.assert_called_once()
    assert len(witnesses) == 1
    assert "reset failed" in witnesses[0]["cleanup_error"]
    assert str(failure) in witnesses[0]["rollout_error"]


@pytest.mark.parametrize("kind", ["normal", "media", "reset", "both", "env_reset"])
def test_cleanup_all_boundaries_and_independent_witness(kind, monkeypatch, tmp_path):
    run, env, client, reset, video = runner(
        monkeypatch,
        reset_failure=RuntimeError("reset failed") if kind in ("reset", "both") else None,
        media_failure=RuntimeError("encoder failed") if kind in ("media", "both") else None,
        env_failure=RuntimeError("env reset failed") if kind == "env_reset" else None,
    )
    witnesses = []
    video_path = tmp_path / "fixture.mp4"
    kwargs = dict(
        server_url="synthetic",
        image_size=256,
        action_horizon=16,
        max_steps=0,
        save_video=video_path,
        latch=1,
        timeout=0.1,
        local_memory_client=client,
        on_cleanup=witnesses.append,
    )
    if kind == "normal":
        assert run(env, **kwargs)[0] is False
    else:
        primary = {
            "media": "encoder failed",
            "reset": "reset failed",
            "both": "encoder failed",
            "env_reset": "env reset failed",
        }[kind]
        with pytest.raises(RuntimeError, match=primary):
            run(env, **kwargs)
    video.assert_called_once()
    assert video.call_args.args[1:] == (video_path, 20)
    reset.assert_called_once()
    client.end.assert_called_once_with(0)
    assert len(witnesses) == 1
    assert witnesses[0]["reset_ok"] == (kind not in ("reset", "both"))
    assert bool(witnesses[0]["media_error"]) == (kind in ("media", "both"))
    assert bool(witnesses[0]["cleanup_error"]) == (kind in ("reset", "both"))
    assert bool(witnesses[0]["rollout_error"]) == (kind == "env_reset")


def test_cleanup_witness_callback_cannot_override_original_error(monkeypatch):
    run, env, client, _, _ = runner(monkeypatch, failure=RuntimeError("original"))
    with pytest.raises(RuntimeError, match="original"):
        run(
            env,
            server_url="synthetic",
            image_size=256,
            action_horizon=16,
            max_steps=1,
            latch=1,
            timeout=0.1,
            local_memory_client=client,
            on_cleanup=Mock(side_effect=OSError("disk full")),
        )
