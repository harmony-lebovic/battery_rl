"""Transfer experiment: a battery policy trained on CAISO, moved to ERCOT.

Questions (from the project brainstorm)
---------------------------------------
1. Zero-shot: how well does a CAISO-trained policy work on ERCOT with no retraining?
2. Fine-tuning: starting from the CAISO policy, how much ERCOT data does it take to match
   (or beat) an agent trained on ERCOT from scratch?
3. Stress test: how do the policies do in ERCOT's most stressful test weeks (the test blocks with
   the largest shortfall when there is no battery)?

Stages
------
1. Source:     DQN on CAISO train days (same setup as the gamma experiment, train.py).
2. Zero-shot:  score the source policy on ERCOT val days.
3. Target:     for each ERCOT data budget (months of training data) and seed, train two agents
               with the same data and the same number of steps:
                 "finetune" - start from the source policy's weights
                 "scratch"  - start from a fresh network
               Both are scored on ERCOT val days every `eval_every` steps.
4. Compare:    jumpstart, steps to reach a threshold, best val reward, and test-day results.
5. Stress:     score chosen policies on the hardest ERCOT test blocks only.

Everything here is importable; runs, figures and tables live in transfer_experiment.ipynb.
Results go to results/transfer/{source,target}/<run name>/ with the same log.json format as
train.py, so finished runs are skipped when a grid is rerun.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import LinearSchedule

from battery_env import REGION_TIMEZONES, BatteryEnv, evaluate
from train import RunConfig, ValidationCallback, greedy_policy, train_run

SOURCE, TARGET = "CISO", "ERCO"
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "transfer"

# ERCOT data budgets to compare, in months of training days (60 = all five years)
DEFAULT_MONTHS = (1, 3, 6, 12, 24, 60)


# ------------------------------------------------------------------ settings

@dataclass
class TransferConfig:
    """One target-region run. `init` and `months` are the experimental variables."""

    init: str                                  # "finetune" (from the source policy) or "scratch"
    months: int                                # ERCOT training data budget, months of train days
    seed: int
    gamma: float = 0.9                         # gamma experiment: 0.7-0.9 best on CAISO; same for source
    source_seed: int | None = None             # source run to start from; None = same as seed
    target_steps: int = 100_000
    eval_every: int = 10_000
    episode_hours: int = 168
    initial_soc: float | str = "random"        # training episodes; evaluation always starts at 0.5
    learning_rate: float = 1e-4                # scratch; also the source's training rate
    finetune_learning_rate: float = 5e-5       # smaller steps so fine-tuning keeps what transfers
    finetune_eps_start: float = 0.1            # less random exploration than a fresh agent's 1.0
    exploration_fraction: float = 0.2
    exploration_final_eps: float = 0.02
    learning_starts: int = 1_000
    exclude_windows: tuple = ()                # optional (start, end) local dates held out of ERCOT train and val
    env_kwargs: dict = field(default_factory=dict)

    # read by train.ValidationCallback, which scores on `region`'s val days
    region: str = TARGET

    @property
    def name(self) -> str:
        return f"{self.init}_months{self.months}_gamma{self.gamma}_seed{self.seed}"


# ------------------------------------------------------------------ data budgets

class LimitedDataEnv(BatteryEnv):
    """BatteryEnv that sees only some months of its split and skips held-out windows.

    months : keep this many (local calendar) months of the split. Calendar months are spread
             evenly over the year (so 3 months = roughly Jan, May, Sep) and the year for each is
             drawn at random, so a small budget is not all one season. None keeps every month.
    month_seed : random seed for the year draw, so finetune and scratch runs see the same months.
    exclude_windows : (start, end) local dates, end exclusive, dropped from the data.
    """

    def __init__(self, region, split="train", months=None, month_seed=0, exclude_windows=(), **kwargs):
        self._months, self._month_seed, self._exclude = months, month_seed, tuple(exclude_windows)
        super().__init__(region, split, **kwargs)

    def _load_split(self, data_path, split):
        data = super()._load_split(data_path, split)
        local = data.index.tz_convert(REGION_TIMEZONES[self.region])
        keep = np.ones(len(data), dtype=bool)
        for start, end in self._exclude:
            keep &= ~((local >= pd.Timestamp(start, tz=local.tz)) & (local < pd.Timestamp(end, tz=local.tz)))
        if self._months is not None:
            keep &= _month_mask(local, self._months, self._month_seed)
        if not keep.any():
            raise ValueError("no rows left after the data budget and held-out windows")
        return data.loc[keep]


def _month_mask(local_index: pd.DatetimeIndex, months: int, seed: int) -> np.ndarray:
    """Pick `months` (year, month) pairs: calendar months evenly spread, years drawn at random.

    Every calendar month is used months // 12 times; the remaining months % 12 are spread evenly
    over the year (e.g. 3 -> Jan, May, Sep).
    """
    available = sorted(set(zip(local_index.year, local_index.month)))
    if months >= len(available):
        return np.ones(len(local_index), dtype=bool)
    rng = np.random.default_rng(seed)
    years = sorted({y for y, _ in available})
    extra = [int(m) + 1 for m in np.floor(np.linspace(0, 12, months % 12, endpoint=False))]
    calendar = list(range(1, 13)) * (months // 12) + extra
    chosen = set()
    for month in calendar:
        options = [y for y in years if (y, month) in available and (y, month) not in chosen]
        chosen.add((int(rng.choice(options)), month))
    pairs = list(zip(local_index.year, local_index.month))
    return np.array([p in chosen for p in pairs])


# ------------------------------------------------------------------ stage 1: source

def train_source(gamma: float, seed: int, results_dir: Path = RESULTS_DIR, **config_kwargs) -> Path:
    """Train (or reuse) the CAISO policy and return the path of its best validation checkpoint."""
    cfg = RunConfig(gamma=gamma, seed=seed, region=SOURCE, **config_kwargs)
    out = Path(results_dir) / "source" / cfg.name
    if not (out / "log.json").exists():
        train_run(cfg, Path(results_dir) / "source")
    return out / "best_model.zip"


# ------------------------------------------------------------------ stage 2: zero-shot

def zero_shot(source_model: Path, split: str = "val", exclude_windows=(), **env_kwargs) -> dict:
    """Score the source policy, unchanged, on the source and target regions."""
    policy = greedy_policy(DQN.load(source_model))
    target_env = LimitedDataEnv(TARGET, split, episode_hours=None, exclude_windows=exclude_windows, **env_kwargs)
    return {"source": evaluate(policy, SOURCE, split, **env_kwargs),
            "target": evaluate_env(policy, target_env)}


def evaluate_env(policy, env: BatteryEnv, blocks=None) -> dict:
    """battery_env.evaluate() for an env that already exists (e.g. with held-out windows removed).

    blocks : which blocks of the env to run (default: all), e.g. hardest_blocks() for the stress test.
    """
    totals = {"unserved": 0.0, "energy_cost": 0.0, "total_reward": 0.0}
    blocks = range(len(env.blocks)) if blocks is None else blocks
    demand = 0.0
    for block in blocks:
        a, b = env.blocks[block]
        demand += float(env.demand[a:b].sum())
        obs, _ = env.reset(options={"block": block})
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs, env))
            totals["unserved"] += info["unserved_energy"]
            totals["energy_cost"] += info["energy_cost"]
            totals["total_reward"] += reward
            done = terminated or truncated
    totals["unserved_pct"] = 100 * totals["unserved"] / demand
    return totals


# ------------------------------------------------------------------ stage 3: target runs

class TargetValidation(ValidationCallback):
    """Scores on the target's val days with the same held-out windows removed."""

    def _evaluate(self) -> None:
        env = LimitedDataEnv(TARGET, "val", episode_hours=None,
                             exclude_windows=self.cfg.exclude_windows, **self.cfg.env_kwargs)
        metrics = evaluate_env(greedy_policy(self.model), env)
        metrics["step"] = self.num_timesteps
        self.evals.append(metrics)
        if metrics["total_reward"] > self.best_reward:
            self.best_reward = metrics["total_reward"]
            self.model.save(self.out_dir / "best_model")


def _make_model(cfg: TransferConfig, env, source_model: Path) -> DQN:
    if cfg.init == "scratch":
        source_cfg = RunConfig(gamma=cfg.gamma, seed=cfg.seed)  # same network and DQN settings as the source
        return DQN("MlpPolicy", env, gamma=cfg.gamma, learning_rate=cfg.learning_rate,
                   buffer_size=source_cfg.buffer_size, learning_starts=cfg.learning_starts,
                   batch_size=source_cfg.batch_size, train_freq=source_cfg.train_freq,
                   target_update_interval=source_cfg.target_update_interval,
                   exploration_fraction=cfg.exploration_fraction,
                   exploration_final_eps=cfg.exploration_final_eps,
                   policy_kwargs={"net_arch": list(source_cfg.net_arch)}, seed=cfg.seed)
    if cfg.init == "finetune":
        # Weights come from the source; the replay buffer starts empty (it is not saved with the model).
        model = DQN.load(source_model, env=env,
                         custom_objects={"learning_rate": cfg.finetune_learning_rate,
                                         "learning_starts": cfg.learning_starts})
        model.set_random_seed(cfg.seed)
        model._setup_lr_schedule()
        model.exploration_schedule = LinearSchedule(cfg.finetune_eps_start, cfg.exploration_final_eps,
                                                    cfg.exploration_fraction)
        return model
    raise ValueError(f"init must be 'finetune' or 'scratch', got {cfg.init!r}")


def target_run(cfg: TransferConfig, results_dir: Path = RESULTS_DIR) -> dict:
    """Train one target-region agent (fine-tuned or from scratch) and save its log."""
    torch.set_num_threads(1)
    out_dir = Path(results_dir) / "target" / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    source_model = train_source(cfg.gamma, cfg.seed if cfg.source_seed is None else cfg.source_seed, results_dir)

    env = Monitor(LimitedDataEnv(TARGET, "train", months=cfg.months, month_seed=cfg.seed,
                                 exclude_windows=cfg.exclude_windows,
                                 episode_hours=cfg.episode_hours, initial_soc=cfg.initial_soc,
                                 **cfg.env_kwargs))
    model = _make_model(cfg, env, source_model)
    callback = TargetValidation(cfg, out_dir)

    start = time.time()
    model.learn(total_timesteps=cfg.target_steps, callback=callback, reset_num_timesteps=True)
    log = {"config": asdict(cfg), "name": cfg.name, "wall_seconds": time.time() - start,
           "train_hours_available": int(len(env.unwrapped.demand)),
           "evals": callback.evals}
    with open(out_dir / "log.json", "w") as f:
        json.dump(log, f, indent=1, default=str)
    return log


def _target_run_message(cfg: TransferConfig, results_dir: Path) -> str:
    log = target_run(cfg, results_dir)
    best = max(e["total_reward"] for e in log["evals"])
    return f"done  {cfg.name}: best val reward {best:.3f} ({log['wall_seconds'] / 60:.1f} min)"


def run_grid(months=DEFAULT_MONTHS, seeds=(0, 1, 2), inits=("finetune", "scratch"),
             results_dir: Path = RESULTS_DIR, n_workers: int = 1, **config_kwargs) -> None:
    """Train every (init, months, seed) run that does not have a log.json yet.

    Source policies are trained first (one per seed) so parallel workers do not race to make them.
    """
    gamma = config_kwargs.get("gamma", TransferConfig.gamma)
    for seed in seeds:
        train_source(gamma, seed, results_dir)
    todo = []
    for init in inits:
        for m in months:
            for seed in seeds:
                cfg = TransferConfig(init=init, months=m, seed=seed, **config_kwargs)
                if (Path(results_dir) / "target" / cfg.name / "log.json").exists():
                    print(f"skip  {cfg.name}")
                else:
                    todo.append(cfg)
    if n_workers <= 1:
        for cfg in todo:
            print(_target_run_message(cfg, results_dir))
        return
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for message in pool.map(_target_run_message, todo, [results_dir] * len(todo)):
            print(message)


# ------------------------------------------------------------------ stage 4: compare

def load_target_logs(results_dir: Path = RESULTS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (curves, best) for every target run: all val evaluations, and each run's best."""
    rows = []
    for path in sorted((Path(results_dir) / "target").glob("*/log.json")):
        log = json.load(open(path))
        c = log["config"]
        for e in log["evals"]:
            rows.append({"run": log["name"], "init": c["init"], "months": c["months"],
                         "seed": c["seed"], **e})
    curves = pd.DataFrame(rows)
    if curves.empty:
        return curves, curves
    best = curves.loc[curves.groupby("run")["total_reward"].idxmax()].reset_index(drop=True)
    return curves, best


def transfer_metrics(curves: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per (init, months): reward at step 0 (jumpstart), first step reaching `threshold`, best reward.

    Compare rows with the same `months`: jumpstart = finetune step-0 reward - scratch step-0 reward.
    Runs that never reach the threshold get NaN for steps_to_threshold.
    """
    def per_run(run):
        run = run.sort_values("step")
        reached = run.loc[run["total_reward"] >= threshold, "step"]
        return pd.Series({"reward_at_step0": run["total_reward"].iloc[0],
                          "steps_to_threshold": reached.iloc[0] if len(reached) else np.nan,
                          "best_reward": run["total_reward"].max()})

    per = curves.groupby(["init", "months", "seed"]).apply(per_run).reset_index()
    return per.groupby(["init", "months"])[["reward_at_step0", "steps_to_threshold", "best_reward"]].agg(["mean", "std"])


def load_best_target_model(init: str, months: int, seed: int, gamma: float = TransferConfig.gamma,
                           results_dir: Path = RESULTS_DIR) -> DQN:
    name = TransferConfig(init=init, months=months, seed=seed, gamma=gamma).name
    return DQN.load(Path(results_dir) / "target" / name / "best_model")


# ------------------------------------------------------------------ stage 5: stress test

def hardest_blocks(region: str = TARGET, split: str = "test", n: int = 6, **env_kwargs) -> list[int]:
    """Indices of the `n` blocks of a split with the largest shortfall when there is no battery.

    Each test block is days 22 to the end of one month, so n=6 picks the six most stressful test
    weeks out of 60. Pass the result to evaluate_env(policy, env, blocks=...).
    """
    env = BatteryEnv(region, split, episode_hours=None, **env_kwargs)
    shortfall = [env.shortfall[a:b].sum() for a, b in env.blocks]
    return [int(i) for i in np.argsort(shortfall)[::-1][:n]]


def stress_test(policies: dict, region: str = TARGET, split: str = "test", n: int = 6, **env_kwargs) -> pd.DataFrame:
    """Score each named policy(obs, env) on the `n` hardest blocks; one row per policy."""
    blocks = hardest_blocks(region, split, n, **env_kwargs)
    rows = {}
    for name, policy in policies.items():
        env = BatteryEnv(region, split, episode_hours=None, **env_kwargs)
        rows[name] = evaluate_env(policy, env, blocks)
    table = pd.DataFrame(rows).T
    table.attrs["blocks"] = blocks
    return table
