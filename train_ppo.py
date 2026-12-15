"""PPO training for the battery environment, scored the same way as the DQN runs.

The proposal says: train DQN and PPO on the CAISO-like grid, compare them, and pick
one for the transfer experiment. train.py covers DQN; this file covers PPO. It
reuses train.py's validation scoring and log format, so the two can be compared
directly.

How PPO differs from DQN
------------------------
DQN learns a value for every action and acts greedily on it. PPO (Schulman et al.,
2017) learns the policy itself:

* An actor network outputs a probability for each of the nine charge/discharge
  levels. A separate critic network estimates the value of the current state.
* It is on-policy. Each update: `n_envs` copies of the environment each run the
  current policy for `n_steps` hours, the policy is improved on that batch for
  `n_epochs` passes, and the batch is thrown away. There is no replay buffer.
* The advantage of an action (how much better it did than the critic expected) is
  estimated with GAE: `gamma` sets how far ahead rewards count, and `gae_lambda`
  trades bias for variance.
* The clipped objective stops any one update from changing an action's probability
  by more than about `clip_range` (20%), which keeps learning stable.
* Exploration comes from sampling actions from the policy, not epsilon-greedy.
  `ent_coef` rewards keeping the probabilities spread out so it does not stop
  exploring too early.

Choices specific to this project
--------------------------------
* Observations are NOT normalized. The saved policy reads the environment's raw
  observations, so battery_env.evaluate() works on it directly, and moving it to
  ERCOT carries no CAISO statistics along.
* Rewards are not rescaled either. Rescaling them during training (VecNormalize) was
  tested and made no difference, so it was left out to keep the code simple.
* Each update uses a large batch: 8 environments x 1,024 hours = 8,192 hours, about 49
  training weeks. In tuning this was the one setting that clearly helped. A likely
  reason (not tested): shortfalls are rare and bunched into a few weeks, so a larger
  batch gives a steadier picture of them.
* Evaluation uses the greedy policy (the most probable action), like DQN.
* An episode ends on a time limit, not because the grid stops. Stable-Baselines3
  handles this by adding the critic's value of the last state to the last reward.

Typical use (in a notebook):

    from train_ppo import PPOConfig, run_sweep, load_logs, load_model
    run_sweep(seeds=(0, 1, 2), n_workers=3)
    curves, best = load_logs()
    model = load_model(best["run"].iloc[0])

Each run writes results/ppo/<run name>/: log.json, best_model.zip, final_model.zip.
A finished run is skipped when the sweep is rerun, unless its settings or the
environment's settings have changed since, in which case it is trained again.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor

import train
from battery_env import BatteryEnv
from train import ValidationCallback

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "ppo"

# The environment settings that define the task. They are saved with every run so a
# rerun can tell when a finished run was trained under different rules.
ENV_SETTINGS = ("battery_capacity", "max_power", "efficiency", "action_levels",
                "allow_firm_charging", "discharge_displaces_firm", "price_min", "price_max",
                "price_exponent", "voll", "wear_cost", "observation_features", "firm_cap")


# ------------------------------------------------------------------ settings

@dataclass
class PPOConfig:
    """Everything that defines one PPO training run."""

    seed: int
    region: str = "CISO"
    label: str = ""                        # optional tag in the run name, for side experiments

    # Training length and scoring
    total_steps: int = 1_000_000
    eval_every: int = 50_000               # score on the validation days about this often
    episode_hours: int = 168               # one week per training episode
    initial_soc: float | str = "random"    # training episodes start at a random charge; evaluation uses 0.5

    # Collecting experience: n_envs * n_steps hours per update
    n_envs: int = 8
    n_steps: int = 1024

    # Learning from each batch
    gamma: float = 0.9                     # same horizon as the DQN used for transfer (about 10 hours)
    gae_lambda: float = 0.95
    n_epochs: int = 10
    batch_size: int = 512
    learning_rate: float = 3e-4
    clip_range: float = 0.2
    ent_coef: float = 0.01
    net_arch: tuple[int, ...] = (64, 64)   # actor and critic each get their own network of this size

    env_kwargs: dict = field(default_factory=dict)  # passed to every BatteryEnv (train and val)

    @property
    def name(self) -> str:
        return f"{self.region}_ppo{self.label}_gamma{self.gamma}_seed{self.seed}"

    @property
    def steps_per_update(self) -> int:
        return self.n_envs * self.n_steps


# ------------------------------------------------------------------ training

def make_train_env(cfg: PPOConfig) -> VecEnv:
    """`n_envs` copies of the training environment, stepped together."""
    def make_one():
        return BatteryEnv(cfg.region, "train", episode_hours=cfg.episode_hours,
                          initial_soc=cfg.initial_soc, **cfg.env_kwargs)

    return VecMonitor(DummyVecEnv([make_one] * cfg.n_envs))  # VecMonitor records each episode's return


def make_model(cfg: PPOConfig, env: VecEnv, verbose: int = 0) -> PPO:
    return PPO(
        "MlpPolicy", env,
        n_steps=cfg.n_steps,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        n_epochs=cfg.n_epochs,
        batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        policy_kwargs={"net_arch": list(cfg.net_arch)},
        seed=cfg.seed,
        device="cpu",  # the networks are small; a GPU would be slower
        verbose=verbose,
    )


class PPOValidation(ValidationCallback):
    """train.py's validation scoring (greedy policy on the val days, keep the best checkpoint).

    Three differences from the DQN version:
    * It scores between updates, never in the middle of collecting a batch, so each score
      belongs to one finished update. Scores land on the first update at or after each
      multiple of `eval_every`, plus one at the very end.
    * It records the return of every training episode itself, because several environments
      run at once.
    * It skips the Q-value and TD-loss diagnostics, which only apply to DQN.
    """

    def __init__(self, cfg: PPOConfig, out_dir: Path):
        super().__init__(cfg, out_dir)
        self.next_eval = cfg.eval_every
        self.train_episode_returns: list[float] = []

    def _evaluate(self) -> None:
        # Same as train.py's, minus q_diagnostics: PPO has no Q-network or replay buffer.
        metrics = self._score()
        metrics["reward_per_hour"] = metrics["total_reward"] / self.val_hours
        metrics["step"] = self.num_timesteps
        self.evals.append(metrics)
        if metrics["total_reward"] > self.best_reward:
            self.best_reward = metrics["total_reward"]
            self.model.save(self.out_dir / "best_model")

    def _on_rollout_start(self) -> None:
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.cfg.eval_every

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:  # set by VecMonitor when an episode finishes
                self.train_episode_returns.append(float(info["episode"]["r"]))
        return True

    def _on_training_end(self) -> None:
        if self.evals[-1]["step"] < self.num_timesteps:
            self._evaluate()  # the policy after the last update


def train_run(cfg: PPOConfig, results_dir: Path = RESULTS_DIR, verbose: int = 0) -> dict:
    """Train one PPO agent and return its log (also saved as log.json)."""
    torch.set_num_threads(1)  # small networks run fastest on one thread; also lets runs share a machine
    out_dir = Path(results_dir) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_train_env(cfg)
    model = make_model(cfg, env, verbose)
    callback = PPOValidation(cfg, out_dir)

    start = time.time()
    model.learn(total_timesteps=cfg.total_steps, callback=callback)
    model.save(out_dir / "final_model")

    log = {
        "algorithm": "PPO",
        "config": _as_json(asdict(cfg)),
        "env": env_settings(cfg),
        "name": cfg.name,
        "wall_seconds": time.time() - start,
        "evals": callback.evals,
        "train_episode_returns": callback.train_episode_returns,
    }
    with open(out_dir / "log.json", "w") as f:
        json.dump(log, f, indent=1, default=str)
    return log


# ------------------------------------------------------------------ sweeps

def env_settings(cfg: PPOConfig) -> dict:
    """The task this config trains on: the environment's rules as it would actually be built."""
    env = BatteryEnv(cfg.region, "train", episode_hours=cfg.episode_hours, **cfg.env_kwargs)
    return _as_json({key: getattr(env, key) for key in ENV_SETTINGS})


def _as_json(value):
    """What `value` looks like after a round trip through a JSON file (tuples become lists)."""
    return json.loads(json.dumps(value))


def is_finished(cfg: PPOConfig, results_dir: Path = RESULTS_DIR) -> bool:
    """True if this run already has a log made with the same settings and environment rules."""
    path = Path(results_dir) / cfg.name / "log.json"
    if not path.exists():
        return False
    with open(path) as f:
        log = json.load(f)
    return log.get("config") == _as_json(asdict(cfg)) and log.get("env") == env_settings(cfg)


def _run_and_report(cfg: PPOConfig, results_dir: Path) -> str:
    log = train_run(cfg, results_dir)
    best = max(e["total_reward"] for e in log["evals"])
    return f"done  {cfg.name}: best val reward {best:.3f} ({log['wall_seconds'] / 60:.1f} min)"


def run_sweep(seeds, results_dir: Path = RESULTS_DIR, n_workers: int = 1, **config_kwargs) -> None:
    """Train one run per seed, skipping runs that are already finished.

    n_workers > 1 trains that many runs at once, each in its own process.
    """
    todo = []
    for seed in seeds:
        cfg = PPOConfig(seed=seed, **config_kwargs)
        if is_finished(cfg, results_dir):
            print(f"skip  {cfg.name} (already done)")
        else:
            todo.append(cfg)

    if n_workers <= 1:
        for cfg in todo:
            print(_run_and_report(cfg, results_dir))
        return
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for message in pool.map(_run_and_report, todo, [results_dir] * len(todo)):
            print(message)


# ------------------------------------------------------------------ results

def load_logs(results_dir: Path = RESULTS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (curves, best) in the same format as train.load_logs(): every validation
    evaluation of every run, and each run's best one."""
    return train.load_logs(results_dir)


def load_model(run: str, which: str = "best", results_dir: Path = RESULTS_DIR) -> PPO:
    """Load a saved model by run name ("best" validation checkpoint or "final").

    Wrap it with train.greedy_policy(model) to score it with battery_env.evaluate().
    """
    return PPO.load(Path(results_dir) / run / f"{which}_model", device="cpu")
