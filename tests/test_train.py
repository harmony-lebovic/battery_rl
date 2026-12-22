"""Checks for train.py. Run with:  python -m pytest test_train.py   (about a minute)

Short training runs (a few thousand steps) check the machinery, not how well DQN learns.
"""

import json
import math

import numpy as np
import pandas as pd

import train
from train import RunConfig, eval_env_kwargs, shortfall_readiness, train_env_kwargs, train_run

SMALL = dict(total_steps=6_000, eval_every=3_000, learning_starts=500)


def _log(tmp_path, name, **kwargs):
    cfg = RunConfig(gamma=0.9, seed=3, **{**SMALL, **kwargs})
    train_run(cfg, tmp_path / name)
    return json.load(open(tmp_path / name / cfg.name / "log.json"))


def test_same_seed_same_run(tmp_path):
    a, b = _log(tmp_path, "a"), _log(tmp_path, "b")
    assert [e["total_reward"] for e in a["evals"]] == [e["total_reward"] for e in b["evals"]]
    assert a["train_episode_returns"] == b["train_episode_returns"]


def test_diagnostics_logged_and_do_not_change_learning(tmp_path, monkeypatch):
    with_diag = _log(tmp_path, "with")
    keys = {"q_mean", "q_mean_per_hour", "q_gap", "td_loss", "td_abs_error", "reward_per_hour", "step"}
    assert keys <= set(with_diag["evals"][0])
    assert math.isnan(with_diag["evals"][0]["td_loss"])          # step 0: buffer still empty
    assert all(np.isfinite(e["td_loss"]) for e in with_diag["evals"][1:])
    # Same run with the diagnostics switched off must learn exactly the same thing
    monkeypatch.setattr(train, "q_diagnostics", lambda model, probe, batch_size=2048: {})
    without = _log(tmp_path, "without")
    assert [e["total_reward"] for e in with_diag["evals"]] == [e["total_reward"] for e in without["evals"]]


def test_initial_soc_has_one_source():
    cfg = RunConfig(gamma=0.9, seed=0, initial_soc="random", env_kwargs={"initial_soc": 0.2, "voll": 50.0})
    assert train_env_kwargs(cfg) == {"initial_soc": "random", "voll": 50.0}   # config field wins in training
    assert eval_env_kwargs(cfg) == {"voll": 50.0}                             # scoring uses the env default


def test_shortfall_events_restart_at_block_boundaries():
    # Block 0 ends in a shortfall and block 1 starts in one: that is two events, not one.
    hours = pd.DataFrame({"block": [0, 0, 1, 1],
                          "shortfall_before_battery": [0.0, 0.1, 0.1, 0.0],
                          "soc_before": [0.9, 0.8, 0.5, 0.4]})
    result = shortfall_readiness(hours)
    assert result["shortfall_events"] == 2
    assert np.isclose(result["soc_at_shortfall_start"], (0.8 + 0.5) / 2)
