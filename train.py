"""DQN training and analysis helpers for the discount-factor (gamma) experiment.

Question: how does the discount factor gamma affect whether a TD agent learns to
hold stored energy for shortfalls hours later? gamma sets the effective planning
horizon, roughly 1 / (1 - gamma) hours: 10 h at 0.9, 100 h at 0.99.

Every run trains Stable-Baselines3 DQN (one-step TD targets with a neural
Q-function) on the CAISO training days. Only gamma and the seed change between
runs. Every `eval_every` steps the greedy policy is scored on the validation
days with battery_env.evaluate(), and the checkpoint with the best validation
reward is kept. Test days are reserved for one final evaluation in the notebook.

Typical use (in a notebook):

    from train import RunConfig, run_sweep, load_logs
    run_sweep(gammas=(0.9, 0.97, 0.99, 0.995), seeds=(0, 1, 2))
    curves, best = load_logs()

Each run writes results/gamma/<run name>/: log.json, best_model.zip, final_model.zip.
Runs that already have a log.json are skipped, so an interrupted sweep resumes.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from battery_env import BatteryEnv, evaluate

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "gamma"


# ------------------------------------------------------------------ settings

@dataclass
class RunConfig:
    """Everything that defines one training run. Only gamma and seed vary in the sweep."""

    gamma: float
    seed: int
    region: str = "CISO"
    total_steps: int = 300_000
    eval_every: int = 20_000
    episode_hours: int = 168               # one week per training episode
    initial_soc: float | str = "random"    # training episodes start at a random charge; evaluation uses 0.5
    learning_rate: float = 1e-4
    buffer_size: int = 100_000
    learning_starts: int = 5_000
    batch_size: int = 128
    train_freq: int = 4
    target_update_interval: int = 2_000
    exploration_fraction: float = 0.2      # epsilon decays over the first 20% of steps
    exploration_final_eps: float = 0.02
    net_arch: tuple[int, ...] = (64, 64)
    env_kwargs: dict = field(default_factory=dict)  # passed to every BatteryEnv (train and val)

    @property
    def name(self) -> str:
        return f"{self.region}_gamma{self.gamma}_seed{self.seed}"


def greedy_policy(model):
    """Wrap a trained model as a policy(obs, env) for battery_env.evaluate()."""
    return lambda obs, env: int(model.predict(obs, deterministic=True)[0])


# ------------------------------------------------------------------ training

class ValidationCallback(BaseCallback):
    """Score the greedy policy on the validation days and keep the best checkpoint."""

    def __init__(self, cfg: RunConfig, out_dir: Path):
        super().__init__()
        self.cfg = cfg
        self.out_dir = out_dir
        self.evals: list[dict] = []
        self.best_reward = -np.inf

    def _evaluate(self) -> None:
        metrics = evaluate(greedy_policy(self.model), self.cfg.region, "val", **self.cfg.env_kwargs)
        metrics["step"] = self.num_timesteps
        self.evals.append(metrics)
        if metrics["total_reward"] > self.best_reward:
            self.best_reward = metrics["total_reward"]
            self.model.save(self.out_dir / "best_model")

    def _on_training_start(self) -> None:
        self._evaluate()  # untrained network, step 0

    def _on_step(self) -> bool:
        if self.num_timesteps % self.cfg.eval_every == 0:
            self._evaluate()
        return True


def train_run(cfg: RunConfig, results_dir: Path = RESULTS_DIR, verbose: int = 0) -> dict:
    """Train one DQN agent and return its log (also saved as log.json)."""
    out_dir = Path(results_dir) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    env = Monitor(BatteryEnv(cfg.region, "train", episode_hours=cfg.episode_hours,
                             initial_soc=cfg.initial_soc, **cfg.env_kwargs))
    model = DQN(
        "MlpPolicy", env,
        gamma=cfg.gamma,
        learning_rate=cfg.learning_rate,
        buffer_size=cfg.buffer_size,
        learning_starts=cfg.learning_starts,
        batch_size=cfg.batch_size,
        train_freq=cfg.train_freq,
        target_update_interval=cfg.target_update_interval,
        exploration_fraction=cfg.exploration_fraction,
        exploration_final_eps=cfg.exploration_final_eps,
        policy_kwargs={"net_arch": list(cfg.net_arch)},
        seed=cfg.seed,
        verbose=verbose,
    )
    callback = ValidationCallback(cfg, out_dir)

    start = time.time()
    model.learn(total_timesteps=cfg.total_steps, callback=callback)
    model.save(out_dir / "final_model")

    log = {
        "config": asdict(cfg),
        "name": cfg.name,
        "wall_seconds": time.time() - start,
        "evals": callback.evals,
        "train_episode_returns": [float(r) for r in env.get_episode_rewards()],
    }
    with open(out_dir / "log.json", "w") as f:
        json.dump(log, f, indent=1, default=str)
    return log


def run_sweep(gammas, seeds, results_dir: Path = RESULTS_DIR, verbose: int = 0, **config_kwargs) -> None:
    """Train every (gamma, seed) pair that does not already have a log.json."""
    for gamma in gammas:
        for seed in seeds:
            cfg = RunConfig(gamma=gamma, seed=seed, **config_kwargs)
            if (Path(results_dir) / cfg.name / "log.json").exists():
                print(f"skip  {cfg.name} (already done)")
                continue
            log = train_run(cfg, results_dir, verbose)
            best = max(e["total_reward"] for e in log["evals"])
            print(f"done  {cfg.name}: best val reward {best:.3f} ({log['wall_seconds'] / 60:.1f} min)")


# ------------------------------------------------------------------ results

def load_logs(results_dir: Path = RESULTS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (curves, best): every validation evaluation, and each run's best one."""
    rows = []
    for path in sorted(Path(results_dir).glob("*/log.json")):
        log = json.load(open(path))
        for e in log["evals"]:
            rows.append({"run": log["name"], "gamma": log["config"]["gamma"],
                         "seed": log["config"]["seed"], **e})
    curves = pd.DataFrame(rows)
    if curves.empty:
        return curves, curves
    best = curves.loc[curves.groupby("run")["total_reward"].idxmax()].reset_index(drop=True)
    return curves, best


def load_model(gamma: float, seed: int, region: str = "CISO", which: str = "best",
               results_dir: Path = RESULTS_DIR) -> DQN:
    """Load a saved model ("best" validation checkpoint or "final")."""
    name = RunConfig(gamma=gamma, seed=seed, region=region).name
    return DQN.load(Path(results_dir) / name / f"{which}_model")


def rollout(policy, region: str, split: str = "val", **env_kwargs) -> pd.DataFrame:
    """Run a policy over every block of a split and return one row per hour (the env's info dict)."""
    env = BatteryEnv(region, split, episode_hours=None, **env_kwargs)
    rows = []
    for block in range(len(env.blocks)):
        obs, _ = env.reset(options={"block": block})
        done = False
        while not done:
            soc_before = env.soc
            obs, reward, terminated, truncated, info = env.step(policy(obs, env))
            rows.append({**info, "soc_before": soc_before, "reward": reward, "block": block})
            done = terminated or truncated
    return pd.DataFrame(rows).set_index("timestamp")


def shortfall_readiness(hours: pd.DataFrame) -> dict:
    """How well a policy arrives at shortfalls: does it hold charge for them?

    soc_at_shortfall_start : mean state of charge going into the first hour of each shortfall event
    empty_during_shortfall : share of shortfall hours that start with the battery below 5% charge
    """
    short = hours["shortfall_before_battery"] > 1e-12
    starts = short & ~short.shift(1, fill_value=False)
    return {
        "soc_at_shortfall_start": float(hours.loc[starts, "soc_before"].mean()),
        "empty_during_shortfall": float((hours.loc[short, "soc_before"] < 0.05).mean()),
        "shortfall_events": int(starts.sum()),
    }
