"""Transfer experiment: a battery policy trained on CAISO, deployed in ERCOT and updated as data arrives.

The operator's story
--------------------
A battery fleet trained on the CAISO-like grid is installed on the ERCOT-like grid. On day one it
runs the CAISO policy as is (zero-shot). Each month the operator collects another month of ERCOT
data and updates the policy, choosing which version to deploy using only the data collected so far.
How fast does the transferred policy improve, and does starting from CAISO beat an agent that
learns from ERCOT data alone ("scratch")?

Design
------
* Source: any saved Stable-Baselines3 policy trained on CAISO by train.py (DQN) or train_ppo.py
  (PPO), loaded from its run folder with Source.from_run(). Its log records the algorithm, its
  training settings and the env rules; the ERCOT env is built with the same rules, and a mismatch
  raises an error (firm capacity differs between regions by design and is not compared).
* Stages: ERCOT training data arrives in calendar order. Stage k uses the first STAGES[k] months
  of ERCOT training days (days 1-16 of each month, as in the rest of the project), starting from
  January 2021. The same model keeps training from stage to stage.
* Each stage: train for steps_per_stage steps on all data so far; every eval_every steps, score the
  greedy policy on the validation days (17-21) of the months collected so far only, and keep the
  best-scoring checkpoint. That checkpoint is the stage's deployed policy: it is scored on all of
  ERCOT's test days (22 to month end, every month of 2021-2025), and on the six hardest test weeks.
  Training continues from the latest weights, not the checkpoint.
* Two agents per seed, trained through the same stages on the same data:
    "finetune": starts from the CAISO policy, with a smaller learning rate (lr_scale times the
                source's) so updates keep what transferred; every other setting is the source's;
    "scratch":  a fresh agent with the source's own algorithm and settings.
  Stage 0 is before any ERCOT training: the CAISO policy as is (zero-shot), or an untrained agent.
* Scoring is continuous (battery_env.evaluate_splits): one unbroken run through all five years of
  ERCOT data, adding up only the hours that count, so no week starts with free charge or ends with
  a reason to empty the battery.
* gap closed = (policy - simple rule) / (perfect-foresight best case - simple rule), on the same
  hours: 0 is no better than the simple rule, 1 matches the best case.

Typical use (in a notebook):

    import transfer as T
    source = T.Source.from_run("results/ppo/CISO_ppo_gamma0.9_seed0")
    sweep, lr_scale = T.lr_sweep(source)             # pick the fine-tuning learning rate on val days
    T.run_grid(source, lr_scale=lr_scale, n_workers=4)
    stages, curves = T.load_transfer_logs(source)

Results go to results/transfer/<source run>/<run name>/: log.json and one checkpoint per stage.
A finished run is skipped when rerun, unless its settings, the source or the env rules changed.
"""

from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

import train
from battery_env import REGION_TIMEZONES, BatteryEnv, no_battery_policy, rule_based_policy
from perfect_foresight import perfect_foresight_plan
from train import greedy_policy, probe_states, q_diagnostics

SOURCE, TARGET = "CISO", "ERCO"
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "transfer"

# Cumulative months of ERCOT training data at each stage, in calendar order from January 2021
DEFAULT_STAGES = (1, 3, 6, 12, 24, 60)
# Training steps per stage when the config leaves them unset: one third of the steps the source
# trained for on CAISO (DQN 300k -> 100k; PPO 1M -> 333,333). Tying the budget to each algorithm's
# own training keeps it fair to both: PPO discards its data after each update and needs more steps
# than DQN, which reuses old hours from its replay buffer. Finetune and scratch always get the same
# budget. A stage's budget is fixed, not tied to its data: compute is cheap for an operator, data is
# what is scarce. Timing check (one CPU thread): DQN about 1,700 steps/s, PPO about 6,600 steps/s,
# one five-year scoring rollout 5-8 s, so a six-stage run takes roughly 9 minutes with either.
STAGE_FRACTION_OF_SOURCE = 1 / 3
DEFAULT_EVAL_EVERY = {"DQN": 10_000, "PPO": 25_000}
STRESS_WEEKS = 6  # number of hardest ERCOT test blocks (largest no-battery shortfall) in the stress test

# A scratch agent with seed s initializes its network with seed s + SCRATCH_SEED_OFFSET, so it never
# starts from the same random weights as the source run that happened to use seed s
SCRATCH_SEED_OFFSET = 1000

# Env rules a source and the target env must share (firm_cap is region-specific by design)
COMPARED_SETTINGS = tuple(k for k in train.ENV_SETTINGS if k != "firm_cap")


# ------------------------------------------------------------------ the source policy

@dataclass
class Source:
    """A trained CAISO policy, read from its run folder (log.json + best_model.zip)."""

    run_dir: Path
    algorithm: str   # "DQN" or "PPO"
    config: dict     # its training settings, as saved in log.json
    env: dict        # the env rules it was trained under

    @property
    def name(self) -> str:
        return self.run_dir.name

    @property
    def path(self) -> Path:
        return self.run_dir / "best_model.zip"

    @property
    def env_kwargs(self) -> dict:
        return dict(self.config.get("env_kwargs", {}))

    @classmethod
    def from_run(cls, run_dir) -> "Source":
        run_dir = Path(run_dir)
        log = json.load(open(run_dir / "log.json"))
        config = log["config"]
        algorithm = log.get("algorithm") or ("PPO" if "n_envs" in config else "DQN")
        if config.get("region", SOURCE) not in (SOURCE, "caiso"):
            raise ValueError(f"{run_dir.name} was trained on {config.get('region')}, not {SOURCE}")
        env = log.get("env")
        if env is None:
            # Logs written before train.py saved the env rules: there is no record of the rules the
            # policy learned under, so the mismatch check cannot catch an outdated run. Assume today's.
            warnings.warn(f"{run_dir.name}/log.json does not record its env rules, so a run trained under "
                          "older rules cannot be detected; assuming today's rules. Retrain it with the "
                          "current train.py to be sure.", stacklevel=2)
            env = train.env_settings(SOURCE, **config.get("env_kwargs", {}))
        if not (run_dir / "best_model.zip").exists():
            raise FileNotFoundError(run_dir / "best_model.zip")
        return cls(run_dir, algorithm.upper(), config, env)

    def check_target_env(self) -> dict:
        """ERCOT env rules under the source's env_kwargs; raise if they differ from the source's rules."""
        target = train.env_settings(TARGET, **self.env_kwargs)
        diff = {k: (self.env.get(k), target.get(k)) for k in COMPARED_SETTINGS if self.env.get(k) != target.get(k)}
        if diff:
            raise ValueError(f"{self.name} was trained under different env rules than the ERCOT env "
                             f"would use (setting: (source, ERCOT)): {diff}")
        return target


def _eval_kwargs(source: Source) -> dict:
    """Env settings for scoring: the source's env_kwargs, starting at the env default charge."""
    return {k: v for k, v in source.env_kwargs.items() if k != "initial_soc"}


# ------------------------------------------------------------------ ERCOT months and data budgets

def _local_months(timestamps: pd.DatetimeIndex, region: str) -> np.ndarray:
    """Local calendar month of each hour as yyyymm (e.g. 202103)."""
    local = timestamps.tz_convert(REGION_TIMEZONES[region])
    return np.asarray(local.year * 100 + local.month)


def target_months() -> list[int]:
    """ERCOT's training months in calendar order (yyyymm)."""
    env = BatteryEnv(TARGET, "train", episode_hours=None)
    return sorted(set(_local_months(env.timestamps, "ercot").tolist()))


class LimitedDataEnv(BatteryEnv):
    """BatteryEnv restricted to the given local calendar months (yyyymm) of its split."""

    def __init__(self, region, split="train", months=None, **kwargs):
        self._months = None if months is None else set(int(m) for m in months)
        super().__init__(region, split, **kwargs)

    def _load_split(self, data_path, split):
        data = super()._load_split(data_path, split)
        if self._months is None:
            return data
        keep = np.isin(_local_months(data.index, self.region), list(self._months))
        if not keep.any():
            raise ValueError("none of the requested months are in this split")
        return data.loc[keep]


# ------------------------------------------------------------------ continuous scoring

def continuous_rollout(policy, region: str = TARGET, until=None, **env_kwargs) -> pd.DataFrame:
    """Run a policy through the data as one unbroken run and return one row per hour.

    Same run as battery_env.evaluate_splits (the charge carries across any gap in the data), but
    every hour is kept, so any set of hours can be scored afterwards from a single rollout.
    until: stop after this timestamp (later hours are not needed, e.g. to validate early stages).
    Columns: split, month (yyyymm, local), reward, unserved, energy_cost, demand, shortfall_before,
    soc_before. The starting charge (initial_soc, default 0.5) applies once, at the first hour.
    """
    env = BatteryEnv(region, "all", episode_hours=None, **env_kwargs)
    last = len(env.demand) if until is None else int(np.searchsorted(env.timestamps, until, side="right"))
    rows = np.zeros((last, 6))
    soc = None
    for start, end in env.blocks:
        if start >= last:
            break
        options = {"start": start} if soc is None else {"start": start, "soc": soc}
        obs, _ = env.reset(options=options)
        for t in range(start, min(end, last)):
            soc_before = env.soc
            obs, reward, terminated, truncated, info = env.step(policy(obs, env))
            rows[t] = (reward, info["unserved_energy"], info["energy_cost"], info["demand"],
                       info["shortfall_before_battery"], soc_before)
        soc = env.soc
    frame = pd.DataFrame(rows, columns=["reward", "unserved", "energy_cost", "demand",
                                        "shortfall_before", "soc_before"], index=env.timestamps[:last])
    frame.insert(0, "split", env.hour_split[:last])
    frame.insert(1, "month", _local_months(env.timestamps[:last], env.region))
    return frame


def summarize(frame: pd.DataFrame, mask) -> dict:
    """Totals over the hours where `mask` is true (an hour-by-hour frame from continuous_rollout)."""
    hours = frame[np.asarray(mask)]
    short = frame["shortfall_before"] > 1e-12
    starts = short & ~short.shift(1, fill_value=False)  # first hour of each shortfall event
    starts = starts[np.asarray(mask)]
    unserved = float(hours["unserved"].sum())
    return {"hours": int(len(hours)),
            "total_reward": float(hours["reward"].sum()),
            "unserved": unserved,
            "unserved_pct": 100 * unserved / float(hours["demand"].sum()),
            "unserved_hours": int((hours["unserved"] > 1e-12).sum()),
            "energy_cost": float(hours["energy_cost"].sum()),
            "soc_at_shortfall_start": float(hours.loc[starts, "soc_before"].mean()) if starts.any() else float("nan")}


def val_mask(frame: pd.DataFrame, months) -> np.ndarray:
    """Validation hours (days 17-21) of the given months only."""
    return ((frame["split"] == "val") & frame["month"].isin(list(months))).to_numpy()


def test_mask(frame: pd.DataFrame) -> np.ndarray:
    """All of ERCOT's test hours (days 22 to month end, every month)."""
    return (frame["split"] == "test").to_numpy()


def stress_mask(frame: pd.DataFrame, n: int = STRESS_WEEKS) -> np.ndarray:
    """Hours of the n test blocks with the largest shortfall when there is no battery."""
    env = BatteryEnv(TARGET, "test", episode_hours=None)
    shortfall = [env.shortfall[a:b].sum() for a, b in env.blocks]
    hardest = np.argsort(shortfall)[::-1][:n]
    stamps = np.concatenate([np.asarray(env.timestamps[env.blocks[i][0]:env.blocks[i][1]]) for i in hardest])
    return np.asarray(frame.index.isin(stamps))


_REFERENCES: dict = {}


def references(env_kwargs: dict) -> dict:
    """Hour-by-hour frames for no battery, the simple rule and the perfect-foresight best case on ERCOT."""
    key = repr(sorted(env_kwargs.items()))
    if key not in _REFERENCES:
        plan = perfect_foresight_plan(TARGET, **env_kwargs)
        best = pd.DataFrame({"split": plan["split"], "month": _local_months(plan.index, "ercot"),
                             "reward": plan["reward"], "unserved": plan["unserved"],
                             "energy_cost": plan["energy_cost"], "demand": plan["demand"],
                             "shortfall_before": plan["shortfall"],
                             "soc_before": plan["soc_end"].shift(1, fill_value=0.5)}, index=plan.index)
        _REFERENCES[key] = {"no battery": continuous_rollout(no_battery_policy, TARGET, **env_kwargs),
                            "simple rule": continuous_rollout(rule_based_policy, TARGET, **env_kwargs),
                            "best case": best}
    return _REFERENCES[key]


def score_on(frame: pd.DataFrame, env_kwargs: dict) -> dict:
    """Test and stress-test metrics for a policy's full rollout, with gap closed on each."""
    refs = references(env_kwargs)
    out = {}
    for label, make_mask in (("test", test_mask), ("stress", stress_mask)):
        m = summarize(frame, make_mask(frame))
        rule = summarize(refs["simple rule"], make_mask(refs["simple rule"]))["total_reward"]
        best = summarize(refs["best case"], make_mask(refs["best case"]))["total_reward"]
        m["gap_closed"] = (m["total_reward"] - rule) / (best - rule)
        out[label] = m
    return out


def reference_table(env_kwargs: dict | None = None) -> pd.DataFrame:
    """Test and stress-test metrics for the three references (no battery, simple rule, best case)."""
    env_kwargs = env_kwargs or {}
    rows = {}
    for name, frame in references(env_kwargs).items():
        scores = score_on(frame, env_kwargs)
        rows[name] = {f"{part}_{k}": v for part, m in scores.items() for k, v in m.items()}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------ one run: settings and models

@dataclass
class TransferConfig:
    """One agent (finetune or scratch, one seed) taken through every stage."""

    init: str                              # "finetune" (from the CAISO policy) or "scratch"
    seed: int
    stages: tuple = DEFAULT_STAGES         # cumulative months of ERCOT data at each stage
    steps_per_stage: int | None = None     # training steps in each stage (None: 1/3 of the source's)
    eval_every: int | None = None          # score on the budget's validation days this often (None: default)
    lr_scale: float = 0.5                  # finetune learning rate = source's x this (see lr_sweep)
    dqn_eps_start: float = 0.1             # DQN exploration at the start of each stage (scratch's first: 1.0)
    label: str = ""                        # optional tag in the run name

    @property
    def name(self) -> str:
        lr = f"_lr{self.lr_scale}" if self.init == "finetune" else ""
        return f"{self.init}{self.label}{lr}_seed{self.seed}"


def _source_cfg(source: Source, seed: int):
    """The source's training config as its own dataclass, with a new seed (for scratch agents)."""
    if source.algorithm == "DQN":
        cls = train.RunConfig
    else:
        import train_ppo  # from the ppo-agent branch
        cls = train_ppo.PPOConfig
    names = {f.name for f in fields(cls)}
    values = {k: (tuple(v) if isinstance(v, list) else v) for k, v in source.config.items() if k in names}
    values["seed"] = seed
    return cls(**values)


def _train_env(source: Source, months):
    """ERCOT training env limited to `months`, shaped as the source's algorithm expects."""
    cfg = source.config
    kwargs = {**source.env_kwargs, "initial_soc": cfg.get("initial_soc", "random")}

    def make_one():
        return LimitedDataEnv(TARGET, "train", months=months, episode_hours=cfg.get("episode_hours", 168), **kwargs)

    if source.algorithm == "DQN":
        return Monitor(make_one())
    return VecMonitor(DummyVecEnv([make_one] * int(cfg.get("n_envs", 8))))


def _train_hours(env) -> int:
    one = env.envs[0] if hasattr(env, "envs") else env
    return int(len(one.unwrapped.demand))


def _make_agent(source: Source, cfg: TransferConfig, env):
    algorithm_cls = DQN
    if source.algorithm == "PPO":
        from stable_baselines3 import PPO
        algorithm_cls = PPO
    if cfg.init == "scratch":
        source_cfg = _source_cfg(source, cfg.seed + SCRATCH_SEED_OFFSET)
        if source.algorithm == "DQN":
            return train.make_model(source_cfg, env)
        import train_ppo
        return train_ppo.make_model(source_cfg, env)
    if cfg.init != "finetune":
        raise ValueError(f"init must be 'finetune' or 'scratch', got {cfg.init!r}")
    overrides = {"learning_rate": source.config["learning_rate"] * cfg.lr_scale}  # all other settings: the source's
    model = algorithm_cls.load(source.path, env=env, device="cpu", custom_objects=overrides)
    model.set_random_seed(cfg.seed)
    return model


def _start_stage(model, source: Source, cfg: TransferConfig, stage_index: int) -> None:
    """Per-stage DQN settings: exploration restarts low, and learning waits only for an empty buffer."""
    if not isinstance(model, DQN):
        return
    first_scratch = cfg.init == "scratch" and stage_index == 0
    start = 1.0 if first_scratch else cfg.dqn_eps_start
    model.exploration_schedule = LinearSchedule(start, source.config.get("exploration_final_eps", 0.02),
                                                source.config.get("exploration_fraction", 0.2))
    empty = model.replay_buffer is None or model.replay_buffer.size() == 0
    model.learning_starts = source.config.get("learning_starts", 5_000) if (empty and first_scratch) else (1_000 if empty else 0)


class StageValidation(BaseCallback):
    """Score on the budget's validation days every eval_every steps and keep the best checkpoint.

    PPO is scored between updates (never mid-batch), DQN on the step. DQN evaluations also log
    train.q_diagnostics.
    """

    def __init__(self, score, eval_every: int, best_path: Path, probe=None):
        super().__init__()
        self.score, self.eval_every, self.best_path, self.probe = score, eval_every, best_path, probe
        self.evals: list[dict] = []
        self.best_reward = -np.inf

    def _evaluate(self) -> None:
        metrics = self.score(self.model)
        if isinstance(self.model, DQN) and self.probe is not None:
            metrics.update(q_diagnostics(self.model, self.probe))
        metrics["step"] = self.num_timesteps
        self.evals.append(metrics)
        if metrics["total_reward"] > self.best_reward:
            self.best_reward = metrics["total_reward"]
            self.model.save(self.best_path)

    @property
    def _on_policy(self) -> bool:
        return not isinstance(self.model, DQN)

    def _on_training_start(self) -> None:
        self._evaluate()  # the policy as the stage begins
        self.next_eval = self.eval_every

    def _on_rollout_start(self) -> None:
        if self._on_policy and self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.eval_every

    def _on_step(self) -> bool:
        if not self._on_policy and self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.eval_every
        return True

    def _on_training_end(self) -> None:
        if self.evals[-1]["step"] < self.num_timesteps:
            self._evaluate()


# ------------------------------------------------------------------ one run

def _run_dir(source: Source, cfg: TransferConfig, results_dir: Path) -> Path:
    return Path(results_dir) / source.name / cfg.name


def _as_json(value):
    return json.loads(json.dumps(value, default=str))


def is_finished(source: Source, cfg: TransferConfig, results_dir: Path = RESULTS_DIR) -> bool:
    """True if this run has a log made with the same settings, source and env rules."""
    path = _run_dir(source, cfg, results_dir) / "log.json"
    if not path.exists():
        return False
    log = json.load(open(path))
    return (log.get("config") == _as_json(asdict(cfg)) and log.get("source", {}).get("env") == source.env
            and log.get("target_env") == train.env_settings(TARGET, **source.env_kwargs))


def transfer_run(source: Source, cfg: TransferConfig, results_dir: Path = RESULTS_DIR) -> dict:
    """Take one agent through every stage and save its log (one checkpoint per stage)."""
    torch.set_num_threads(1)
    target_env = source.check_target_env()
    out_dir = _run_dir(source, cfg, results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    months = target_months()
    eval_kwargs = _eval_kwargs(source)
    probe = probe_states(TARGET, **eval_kwargs) if source.algorithm == "DQN" else None
    start = time.time()
    steps_per_stage = cfg.steps_per_stage or round(source.config["total_steps"] * STAGE_FRACTION_OF_SOURCE)
    eval_every = cfg.eval_every or DEFAULT_EVAL_EVERY[source.algorithm]

    env = _train_env(source, months[:cfg.stages[0]])
    model = _make_agent(source, cfg, env)
    full = continuous_rollout(greedy_policy(model), TARGET, **eval_kwargs)
    stage_logs = [{"stage": 0, "months": 0, "steps_total": 0, **score_on(full, eval_kwargs)}]

    steps_total = 0
    for k, n_months in enumerate(cfg.stages):
        seen = months[:n_months]
        if k > 0:
            env = _train_env(source, seen)
            model.set_env(env)
        _start_stage(model, source, cfg, k)
        # validation days (17-21) of the last month seen end before its 22nd: no need to roll further
        until = pd.Timestamp(f"{seen[-1] // 100}-{seen[-1] % 100:02d}-22", tz=REGION_TIMEZONES["ercot"]).tz_convert("UTC")

        def score(m, seen=seen, until=until):
            frame = continuous_rollout(greedy_policy(m), TARGET, until=until, **eval_kwargs)
            result = summarize(frame, val_mask(frame, seen))
            result["reward_per_hour"] = result["total_reward"] / max(result["hours"], 1)
            return result

        best_path = out_dir / f"stage{k + 1}_best"
        callback = StageValidation(score, eval_every, best_path, probe)
        model.learn(total_timesteps=steps_per_stage, callback=callback, reset_num_timesteps=True)
        best = callback.evals[int(np.argmax([e["total_reward"] for e in callback.evals]))]

        deployed = type(model).load(best_path, device="cpu")
        full = continuous_rollout(greedy_policy(deployed), TARGET, **eval_kwargs)
        stage_logs.append({"stage": k + 1, "months": n_months, "last_month": seen[-1],
                           "train_hours": _train_hours(env),
                           "steps_total": steps_total + steps_per_stage,
                           "best_step_in_stage": int(best["step"]),
                           "best_val": best,
                           "evals": [{**e, "step_total": steps_total + e["step"]} for e in callback.evals],
                           **score_on(full, eval_kwargs)})
        steps_total += steps_per_stage

    log = {"config": _as_json(asdict(cfg)), "name": cfg.name,
           "source": {"name": source.name, "algorithm": source.algorithm, "path": str(source.path),
                      "config": source.config, "env": source.env},
           "target_env": target_env, "months_in_order": months,
           "steps_per_stage": steps_per_stage, "eval_every": eval_every,
           "wall_seconds": time.time() - start, "stages": stage_logs}
    with open(out_dir / "log.json", "w") as f:
        json.dump(log, f, indent=1, default=str)
    return log


# ------------------------------------------------------------------ grids, the learning-rate sweep, results

def _run_message(source: Source, cfg: TransferConfig, results_dir: Path) -> str:
    log = transfer_run(source, cfg, results_dir)
    last = log["stages"][-1]["test"]
    return f"done  {cfg.name}: final test reward {last['total_reward']:.2f}, gap closed {last['gap_closed']:.2f} ({log['wall_seconds'] / 60:.1f} min)"


def run_grid(source: Source, seeds=train.DEFAULT_SEEDS, inits=("finetune", "scratch"),
             results_dir: Path = RESULTS_DIR, n_workers: int = 1, **config_kwargs) -> None:
    """Run every (init, seed) agent through all stages, skipping finished runs."""
    source.check_target_env()
    references(_eval_kwargs(source))  # solve the best case once, before workers start
    todo = []
    for init in inits:
        for seed in seeds:
            cfg = TransferConfig(init=init, seed=seed, **config_kwargs)
            if is_finished(source, cfg, results_dir):
                print(f"skip  {cfg.name}")
            else:
                todo.append(cfg)
    if n_workers <= 1:
        for cfg in todo:
            print(_run_message(source, cfg, results_dir))
        return
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for message in pool.map(_run_message, [source] * len(todo), todo, [results_dir] * len(todo)):
            print(message)


def lr_sweep(source: Source, scales=(0.25, 0.5, 1.0), seeds=(0, 1), stages=(1, 3, 6, 12),
             results_dir: Path = RESULTS_DIR, n_workers: int = 1, **config_kwargs) -> tuple[pd.DataFrame, float]:
    """Pick the fine-tuning learning rate (as a multiple of the source's) on validation days only.

    Runs finetune agents through the first few stages for each scale and compares their best
    budget-validation reward per hour at each stage. Returns (table, chosen scale): the scale with
    the highest mean over stages and seeds. Test days are not used.

    The sweep runs to 12 months because ERCOT's first months have almost no shortfall on their
    validation days (none in January 2021, one month with any by March), so the early stages barely
    tell the learning rates apart; the later stages carry most of the comparison.
    """
    for scale in scales:
        run_grid(source, seeds=seeds, inits=("finetune",), results_dir=results_dir, n_workers=n_workers,
                 stages=tuple(stages), lr_scale=scale, label="_lrsweep", **config_kwargs)
    rows = []
    for scale in scales:
        for seed in seeds:
            cfg = TransferConfig(init="finetune", seed=seed, stages=tuple(stages), lr_scale=scale,
                                 label="_lrsweep", **config_kwargs)
            log = json.load(open(_run_dir(source, cfg, results_dir) / "log.json"))
            for st in log["stages"][1:]:
                rows.append({"lr_scale": scale, "seed": seed, "months": st["months"],
                             "best_val_reward_per_hour": st["best_val"]["reward_per_hour"]})
    table = pd.DataFrame(rows).pivot_table(index="lr_scale", columns="months",
                                           values="best_val_reward_per_hour", aggfunc="mean")
    table["mean"] = table.mean(axis=1)
    return table, float(table["mean"].idxmax())


def load_transfer_logs(source: Source, results_dir: Path = RESULTS_DIR,
                       include_sweep: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (stages, curves): one row per agent and stage (test and stress metrics), and every
    validation evaluation during training."""
    stage_rows, curve_rows = [], []
    for path in sorted((Path(results_dir) / source.name).glob("*/log.json")):
        log = json.load(open(path))
        c = log["config"]
        if "_lrsweep" in c.get("label", "") and not include_sweep:
            continue
        key = {"run": log["name"], "init": c["init"], "seed": c["seed"], "lr_scale": c["lr_scale"]}
        for st in log["stages"]:
            row = {**key, "stage": st["stage"], "months": st["months"], "steps_total": st["steps_total"]}
            for part in ("test", "stress"):
                row.update({f"{part}_{k}": v for k, v in st[part].items()})
            stage_rows.append(row)
            for e in st.get("evals", []):
                curve_rows.append({**key, "stage": st["stage"], "months": st["months"], **e})
    return pd.DataFrame(stage_rows), pd.DataFrame(curve_rows)


def load_stage_model(source: Source, cfg: TransferConfig, stage: int, results_dir: Path = RESULTS_DIR):
    """The deployed checkpoint of a stage (1 = first month of ERCOT data)."""
    cls = DQN
    if source.algorithm == "PPO":
        from stable_baselines3 import PPO
        cls = PPO
    return cls.load(_run_dir(source, cfg, results_dir) / f"stage{stage}_best", device="cpu")
