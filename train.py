"""Shared DQN training module: configuration, training with validation checkpoints, analysis.

Used directly by the discount-factor experiment (gamma_experiment.ipynb) and as the training
base for the CAISO -> ERCOT transfer experiment (transfer.py).

Every run trains Stable-Baselines3 DQN (one-step TD targets with a neural Q-function) on one
region's training days. Every `eval_every` steps the greedy policy is scored on the validation
days with battery_env.evaluate(), the checkpoint with the best validation reward is kept, and
learning diagnostics are logged alongside (see q_diagnostics). Test days are reserved for one
final evaluation in a notebook.

Typical use (in a notebook):

    from train import RunConfig, run_sweep, load_logs
    run_sweep(gammas=(0.7, 0.9), seeds=DEFAULT_SEEDS)
    curves, best = load_logs()

Each run writes <results_dir>/<run name>/: log.json, best_model.zip, final_model.zip
(default results_dir: results/gamma). Runs that already have a log.json are skipped, so an
interrupted sweep resumes.

Starting state of charge: training episodes use RunConfig.initial_soc (default "random");
validation and test scoring always use the env's fixed default (0.5). An "initial_soc" inside
env_kwargs is ignored for both, so there is one place to set it.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from battery_env import BatteryEnv, evaluate

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "gamma"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)

# The environment settings that define the task, saved with every run (same list as train_ppo.py),
# so a later step (e.g. transfer.py) can check that a policy is used under the rules it learned.
ENV_SETTINGS = ("battery_capacity", "max_power", "efficiency", "action_levels",
                "allow_firm_charging", "discharge_displaces_firm", "price_min", "price_max",
                "price_exponent", "voll", "wear_cost", "observation_features", "firm_cap")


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
    env_kwargs: dict = field(default_factory=dict)  # passed to every BatteryEnv (train and val), except initial_soc

    @property
    def name(self) -> str:
        return f"{self.region}_gamma{self.gamma}_seed{self.seed}"


def train_env_kwargs(cfg) -> dict:
    """BatteryEnv settings for training: env_kwargs, with the config's initial_soc taking precedence."""
    return {**cfg.env_kwargs, "initial_soc": cfg.initial_soc}


def eval_env_kwargs(cfg) -> dict:
    """BatteryEnv settings for scoring: env_kwargs without initial_soc, so scoring starts at the env default (0.5)."""
    return {k: v for k, v in cfg.env_kwargs.items() if k != "initial_soc"}


def greedy_policy(model):
    """Wrap a trained model as a policy(obs, env) for battery_env.evaluate()."""
    return lambda obs, env: int(model.predict(obs, deterministic=True)[0])


# ------------------------------------------------------------------ learning diagnostics

def probe_states(region: str, n: int = 2000, seed: int = 0, **env_kwargs) -> np.ndarray:
    """A fixed set of observations for tracking Q-values: random validation hours, random charge.

    The same seed gives the same states, so Q-values are comparable across checkpoints and runs.
    """
    env = BatteryEnv(region, "val", episode_hours=None, **env_kwargs)
    rng = np.random.default_rng(seed)
    hours = rng.choice(len(env.demand), size=min(n, len(env.demand)), replace=False)
    env._end = len(env.demand)
    states = []
    for t, soc in zip(hours, rng.uniform(0.0, 1.0, len(hours))):
        env.current_step, env.energy = int(t), float(soc) * env.battery_capacity
        states.append(env._observation())
    return np.array(states, dtype=np.float32)


def q_diagnostics(model: DQN, probe: np.ndarray, batch_size: int = 2048) -> dict:
    """How the Q-network is doing, separate from how well its greedy policy scores.

    q_mean          : mean over the probe states of max_a Q(s, a), the value the agent expects
    q_mean_per_hour : q_mean * (1 - gamma), the same on a per-hour reward scale; compare it with the
                      actual validation reward per hour to see over- or under-estimation
    q_gap           : mean gap between the best and second-best action's Q-value (how decisive it is)
    td_loss         : Huber loss of the current network against its TD targets, on a replay sample
    td_abs_error    : mean |Q(s, a) - (r + gamma * max_a' Q_target(s', a'))| on the same sample

    The replay sample uses its own draw and restores NumPy's random state, so logging does not
    change what the agent learns. TD values are NaN until the buffer holds batch_size transitions.
    """
    with torch.no_grad():
        q = model.q_net(torch.as_tensor(probe, device=model.device))
        top2 = torch.topk(q, 2, dim=1).values
        out = {"q_mean": float(top2[:, 0].mean()),
               "q_gap": float((top2[:, 0] - top2[:, 1]).mean())}
        out["q_mean_per_hour"] = out["q_mean"] * (1 - model.gamma)
        out["td_loss"] = out["td_abs_error"] = float("nan")
        if model.replay_buffer is not None and model.replay_buffer.size() >= batch_size:
            state = np.random.get_state()
            try:
                s = model.replay_buffer.sample(batch_size)
            finally:
                np.random.set_state(state)
            next_q = model.q_net_target(s.next_observations).max(dim=1, keepdim=True).values
            target = s.rewards + (1 - s.dones) * model.gamma * next_q
            current = model.q_net(s.observations).gather(1, s.actions.long())
            out["td_loss"] = float(F.smooth_l1_loss(current, target))
            out["td_abs_error"] = float((current - target).abs().mean())
    return out


# ------------------------------------------------------------------ training

class ValidationCallback(BaseCallback):
    """Score the greedy policy on the validation days, log diagnostics, keep the best checkpoint.

    Subclasses change what "validation" means by overriding _score (transfer.py does).
    """

    def __init__(self, cfg: RunConfig, out_dir: Path):
        super().__init__()
        self.cfg = cfg
        self.out_dir = out_dir
        self.evals: list[dict] = []
        self.best_reward = -np.inf
        self.probe = probe_states(cfg.region, **eval_env_kwargs(cfg))
        self.val_hours = len(BatteryEnv(cfg.region, "val", episode_hours=None, **eval_env_kwargs(cfg)).demand)

    def _score(self) -> dict:
        return evaluate(greedy_policy(self.model), self.cfg.region, "val", **eval_env_kwargs(self.cfg))

    def _evaluate(self) -> None:
        metrics = self._score()
        metrics["reward_per_hour"] = metrics["total_reward"] / self.val_hours
        metrics.update(q_diagnostics(self.model, self.probe))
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


def env_settings(region: str, **env_kwargs) -> dict:
    """The task a policy trains on: the env's rules as they would actually be built (JSON-ready)."""
    env = BatteryEnv(region, "train", **env_kwargs)
    return json.loads(json.dumps({key: getattr(env, key) for key in ENV_SETTINGS}))


def make_model(cfg: RunConfig, env, verbose: int = 0) -> DQN:
    """A fresh DQN agent with this config's settings (also used for transfer.py's scratch agents)."""
    return DQN(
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


def train_run(cfg: RunConfig, results_dir: Path = RESULTS_DIR, verbose: int = 0) -> dict:
    """Train one DQN agent and return its log (also saved as log.json)."""
    out_dir = Path(results_dir) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    env = Monitor(BatteryEnv(cfg.region, "train", episode_hours=cfg.episode_hours, **train_env_kwargs(cfg)))
    model = make_model(cfg, env, verbose)
    callback = ValidationCallback(cfg, out_dir)

    start = time.time()
    model.learn(total_timesteps=cfg.total_steps, callback=callback)
    model.save(out_dir / "final_model")

    log = {
        "algorithm": "DQN",
        "config": asdict(cfg),
        "env": env_settings(cfg.region, **eval_env_kwargs(cfg)),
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
    # An event starts where the previous hour of the same block had no shortfall
    previous = short.groupby(hours["block"].to_numpy()).shift(1, fill_value=False)
    starts = short & ~previous
    return {
        "soc_at_shortfall_start": float(hours.loc[starts, "soc_before"].mean()),
        "empty_during_shortfall": float((hours.loc[short, "soc_before"] < 0.05).mean()),
        "shortfall_events": int(starts.sum()),
    }
