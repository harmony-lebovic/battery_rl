"""Checks for train_ppo.py. Run with:  python test_train_ppo.py   (or pytest)

Each check trains a very small PPO run (a few seconds) in a temporary folder, so
nothing here touches results/.
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from battery_env import BatteryEnv, evaluate
from train import greedy_policy
from train_ppo import PPOConfig, is_finished, load_logs, load_model, run_sweep, train_run


def small_config(**changes) -> PPOConfig:
    """Two updates of 1,024 hours each, scored on the validation days after each one."""
    settings = dict(seed=0, total_steps=2048, eval_every=1024, n_envs=4, n_steps=256, batch_size=128)
    settings.update(changes)
    return PPOConfig(**settings)


def test_run_writes_log_and_checkpoints():
    with tempfile.TemporaryDirectory() as folder:
        cfg = small_config()
        log = train_run(cfg, Path(folder))
        out = Path(folder) / cfg.name
        assert (out / "best_model.zip").exists() and (out / "final_model.zip").exists()
        assert json.load(open(out / "log.json"))["name"] == cfg.name

        # Same keys as the DQN logs from train.py, so both can be read the same way
        assert {"config", "name", "wall_seconds", "evals", "train_episode_returns"} <= set(log)
        assert {"step", "total_reward", "unserved_pct", "energy_cost"} <= set(log["evals"][0])

        # One training episode is one week in each of the 4 environments
        assert len(log["train_episode_returns"]) == 4 * (2048 // 4 // 168)


def test_scores_are_taken_between_updates():
    # Step 0 (untrained), then after each finished update, ending with the final policy
    with tempfile.TemporaryDirectory() as folder:
        cfg = small_config()
        steps = [e["step"] for e in train_run(cfg, Path(folder))["evals"]]
        assert steps == [0, 1024, 2048], steps
        assert all(step % cfg.steps_per_update == 0 for step in steps)

    # A total that is not a whole number of updates still ends with a score of the final policy
    with tempfile.TemporaryDirectory() as folder:
        steps = [e["step"] for e in train_run(small_config(total_steps=1500), Path(folder))["evals"]]
        assert steps == [0, 1024, 2048], steps


def test_saved_checkpoint_reproduces_its_logged_score():
    # The best checkpoint must work on raw observations with nothing else saved alongside it,
    # and "best" must really be the highest-scoring evaluation.
    with tempfile.TemporaryDirectory() as folder:
        cfg = small_config()
        log = train_run(cfg, Path(folder))
        best_logged = max(e["total_reward"] for e in log["evals"])
        model = load_model(cfg.name, results_dir=Path(folder))
        again = evaluate(greedy_policy(model), cfg.region, "val")["total_reward"]
        assert np.isclose(again, best_logged), (again, best_logged)

        # It picks a valid action from any observation, in either region
        for region in ("CISO", "ERCO"):
            env = BatteryEnv(region, "test")
            obs, _ = env.reset(seed=0)
            assert env.action_space.contains(greedy_policy(model)(obs, env))


def test_same_seed_gives_same_run():
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        a = train_run(small_config(), Path(first))
        b = train_run(small_config(), Path(second))
        assert [e["total_reward"] for e in a["evals"]] == [e["total_reward"] for e in b["evals"]]
        assert a["train_episode_returns"] == b["train_episode_returns"]

        other_seed = train_run(small_config(seed=1), Path(first))
        assert other_seed["train_episode_returns"] != a["train_episode_returns"]


def test_env_kwargs_reach_training_and_validation():
    # With no wear cost and a tiny battery, the logged validation score must match scoring
    # the saved policy under those same rules (and not under the default rules).
    rules = dict(wear_cost=0.0, battery_capacity=0.5)
    with tempfile.TemporaryDirectory() as folder:
        cfg = small_config(env_kwargs=rules)
        log = train_run(cfg, Path(folder))
        assert log["env"]["wear_cost"] == 0.0 and log["env"]["battery_capacity"] == 0.5
        model = load_model(cfg.name, which="final", results_dir=Path(folder))
        same_rules = evaluate(greedy_policy(model), cfg.region, "val", **rules)["total_reward"]
        default_rules = evaluate(greedy_policy(model), cfg.region, "val")["total_reward"]
        assert np.isclose(log["evals"][-1]["total_reward"], same_rules)
        assert not np.isclose(same_rules, default_rules)


def test_sweep_skips_finished_runs_and_redoes_changed_ones():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        small = dict(total_steps=1024, eval_every=1024, n_envs=4, n_steps=256, batch_size=128)
        run_sweep(seeds=(0, 1), results_dir=folder, **small)
        cfg = PPOConfig(seed=0, **small)
        assert is_finished(cfg, folder) and is_finished(PPOConfig(seed=1, **small), folder)

        log_file = folder / cfg.name / "log.json"
        written = log_file.stat().st_mtime_ns
        run_sweep(seeds=(0, 1), results_dir=folder, **small)
        assert log_file.stat().st_mtime_ns == written  # skipped, not retrained

        # A different training setting or different environment rules is not "finished"
        assert not is_finished(PPOConfig(seed=0, **{**small, "ent_coef": 0.0}), folder)
        assert not is_finished(PPOConfig(seed=0, env_kwargs={"efficiency": 0.9}, **small), folder)

        # A log from before the environment's defaults changed is not "finished" either
        log = json.load(open(log_file))
        log["env"]["efficiency"] = 0.90
        json.dump(log, open(log_file, "w"))
        assert not is_finished(cfg, folder)

        curves, best = load_logs(folder)
        assert len(best) == 2 and set(curves["seed"]) == {0, 1}


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
    print(f"\nAll {len(tests)} checks passed.")
