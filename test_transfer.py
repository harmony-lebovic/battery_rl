"""Tests for transfer.py: data budgets, scoring masks and the source checks (no training)."""

import json

import numpy as np
import pytest

import train
import transfer as T
from battery_env import BatteryEnv, evaluate_splits, rule_based_policy


def test_months_are_in_calendar_order_and_stages_fit():
    months = T.target_months()
    assert months == sorted(months)
    assert months[0] == 202101 and len(months) == 60
    assert max(T.DEFAULT_STAGES) <= len(months)


def test_limited_env_keeps_only_training_days_of_the_given_months():
    months = T.target_months()[:3]
    env = T.LimitedDataEnv("ERCO", "train", months=months, episode_hours=None)
    seen = set(T._local_months(env.timestamps, "ercot").tolist())
    assert seen == set(months)
    local_days = env.timestamps.tz_convert("America/Chicago").day
    assert local_days.max() <= 16
    with pytest.raises(ValueError):
        T.LimitedDataEnv("ERCO", "train", months=[199901], episode_hours=None)


def test_continuous_rollout_matches_evaluate_splits():
    frame = T.continuous_rollout(rule_based_policy, "ERCO")
    splits = evaluate_splits(rule_based_policy, "ERCO")
    for name, metrics in splits.items():
        hours = frame[frame["split"] == name]
        assert len(hours) == metrics["hours"]
        assert hours["reward"].sum() == pytest.approx(metrics["total_reward"], abs=1e-9)
        assert hours["unserved"].sum() == pytest.approx(metrics["unserved"], abs=1e-9)


def test_rollout_can_stop_early_without_changing_earlier_hours():
    full = T.continuous_rollout(rule_based_policy, "ERCO")
    cut = full.index[5000]
    short = T.continuous_rollout(rule_based_policy, "ERCO", until=cut)
    assert len(short) == 5001
    assert np.allclose(short["reward"], full["reward"].iloc[:5001])


def test_validation_mask_uses_only_the_months_seen():
    frame = T.continuous_rollout(rule_based_policy, "ERCO")
    months = T.target_months()[:3]
    mask = T.val_mask(frame, months)
    days = frame.index[mask].tz_convert("America/Chicago").day
    assert set(frame.loc[mask, "month"]) == set(months)
    assert days.min() >= 17 and days.max() <= 21
    assert not (mask & T.test_mask(frame)).any()


def test_gap_closed_is_zero_for_rule_and_one_for_best_case():
    refs = T.references({})
    assert T.score_on(refs["simple rule"], {})["test"]["gap_closed"] == pytest.approx(0.0)
    assert T.score_on(refs["best case"], {})["test"]["gap_closed"] == pytest.approx(1.0)
    assert T.stress_mask(refs["simple rule"]).sum() > 0


def _fake_source(tmp_path, env):
    run = tmp_path / "CISO_gamma0.9_seed0"
    run.mkdir()
    (run / "best_model.zip").write_bytes(b"")
    cfg = {"gamma": 0.9, "seed": 0, "region": "CISO", "learning_rate": 1e-4, "env_kwargs": {}}
    (run / "log.json").write_text(json.dumps({"config": cfg, "env": env}))
    return T.Source.from_run(run)


def test_log_without_env_rules_warns(tmp_path):
    run = tmp_path / "CISO_gamma0.9_seed0"
    run.mkdir()
    (run / "best_model.zip").write_bytes(b"")
    (run / "log.json").write_text(json.dumps({"config": {"region": "CISO", "learning_rate": 1e-4}}))
    with pytest.warns(UserWarning, match="does not record its env rules"):
        T.Source.from_run(run)


def test_source_env_mismatch_is_caught(tmp_path):
    env = train.env_settings("CISO")
    source = _fake_source(tmp_path, env)
    assert source.algorithm == "DQN"      # inferred from a log without "algorithm"
    source.check_target_env()             # same rules: fine (firm_cap differs by region, not compared)
    source.env = {**env, "efficiency": 0.9}
    with pytest.raises(ValueError, match="efficiency"):
        source.check_target_env()
