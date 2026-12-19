"""Shared Gymnasium environment for grid-scale battery dispatch.

Builds on Valerie's BatteryEnv (data_microenvironment_Valerie/battery_env.ipynb).
It keeps her class name, battery parameters (battery_capacity, max_power,
efficiency), action order (charge ... idle ... discharge), observation order
(state of charge first) and info keys (unserved_energy, grid_charge,
grid_discharge, soc).

Units
-----
Harmony's normalized data (data/<region>_norm.csv): 1.0 = the region's average
hourly demand on training days. Each step is one hour, so power and energy share units.
battery_capacity=2.0 stores two hours of average demand.

What happens each hour
----------------------
1. Solar and wind serve demand first. Extra renewable energy can charge the
   battery for free.
2. Firm capacity (a constant block standing in for gas, nuclear, hydro and
   imports) serves what it can of the rest. Spare firm capacity can also charge
   the battery, which raises firm output and so costs more.
3. When discharging, the battery first covers any shortfall, then replaces firm
   output, which lowers firm output and saves its cost.
4. Whatever demand is still unmet is unserved energy.

Battery: 85% round-trip efficiency (NREL 2025 ATB, utility-scale Li-ion), split
evenly between charging and discharging. max_power limits the energy crossing the
grid connection (the inverter rating) in either direction.

Reward
------
The cost of serving demand, scaled so one unit of unserved energy costs 1:

    reward = -( unserved + (energy_cost + wear_cost * energy_moved) / voll )

    energy_cost = C(firm output after the battery) - C(firm output before the battery)

Price and firm cost
-------------------
Firm plants run in merit order, cheapest first, so the price of the last unit of
firm output x (the marginal price) rises with x:

    price(x) = price_min + (price_max - price_min) * (x / firm_cap) ** price_exponent

C(x), the total cost of producing x units of firm output, is the area under that
curve. The battery is charged or credited with the change in C its action causes,
not price x quantity, so large moves earn diminishing returns: displacing firm
output switches off the most expensive plants first, and buying firm energy
switches on progressively more expensive ones. This is a system-cost (operator)
view, not market payments.

The price the agent observes is the price before the battery acts: price(firm_used),
or 0 in hours with a renewable surplus. Both regions use the same curve, so costs
differ only because of when renewables are available.

Splits
------
prepare_region.ipynb assigns each hour to a split by its local calendar day:
days 1-16 of each month are "train", 17-21 "val", and 22 to the end of the month
"test". Validation blocks are 5 days (120 hours), so a "val" environment needs
episode_hours <= 120 or episode_hours=None; evaluate() uses whole blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

# --------------------------------------------------------------------- settings

DATA_DIR = Path(__file__).resolve().parent / "data"

# Valerie's region codes and Harmony's file names both work
REGION_NAMES = {"CISO": "caiso", "ERCO": "ercot", "caiso": "caiso", "ercot": "ercot"}
REGION_TIMEZONES = {"caiso": "America/Los_Angeles", "ercot": "America/Chicago"}

# Each action is a fraction of max_power: positive = charge, 0 = idle, negative = discharge.
# Nine levels so the battery can match typical shortfalls: about 90% of shortfall hours are
# smaller than 0.25 (half of max_power), and the smallest level here is 0.1 * 0.5 = 0.05.
# (1.0, 0.0, -1.0) reproduces Valerie's three actions: 0 = charge, 1 = idle, 2 = discharge.
DEFAULT_ACTION_LEVELS = (1.0, 0.5, 0.25, 0.1, 0.0, -0.1, -0.25, -0.5, -1.0)

SPLITS = ("train", "val", "test", "all")

# What the agent can observe, with fixed bounds shared by both regions.
# "margin" = renewables + firm capacity - demand; negative means a shortfall.
# It shows how tight the grid is even though firm capacity differs by region.
FEATURE_BOUNDS = {
    "soc": (0.0, 1.0),
    "demand": (0.0, 10.0),
    "solar": (0.0, 10.0),
    "wind": (0.0, 10.0),
    "price": (0.0, 10.0),
    "margin": (-10.0, 10.0),
    "firm_cap": (0.0, 10.0),
    "hour_sin": (-1.0, 1.0),
    "hour_cos": (-1.0, 1.0),
    "doy_sin": (-1.0, 1.0),
    "doy_cos": (-1.0, 1.0),
}
DEFAULT_FEATURES = ("soc", "demand", "solar", "wind", "price", "margin",
                    "hour_sin", "hour_cos", "doy_sin", "doy_cos")

ONE_HOUR = pd.Timedelta(hours=1)


# ------------------------------------------------------------- one hour's flows

@dataclass
class HourFlows:
    """Energy the battery moved in one hour, measured on the grid side."""

    charge_renewable: float = 0.0     # free surplus stored
    charge_firm: float = 0.0          # bought from spare firm capacity
    discharge_shortfall: float = 0.0  # covered demand that would have gone unserved
    discharge_displace: float = 0.0   # replaced firm output

    @property
    def charged(self) -> float:
        return self.charge_renewable + self.charge_firm

    @property
    def discharged(self) -> float:
        return self.discharge_shortfall + self.discharge_displace


# ------------------------------------------------------------------ environment

class BatteryEnv(gym.Env):
    """One battery on a CAISO-like or ERCOT-like grid, stepped hour by hour.

    Parameters
    ----------
    region : "CISO"/"caiso" or "ERCO"/"ercot"
    split : "train", "val", "test" or "all"
    battery_capacity : energy the battery holds, in hours of average demand
    max_power : most energy it can charge or discharge in one hour
    efficiency : round-trip efficiency; losses are split evenly between charging and discharging
    initial_soc : state of charge at the start of each episode: a number in [0, 1], or "random"
        for a uniform draw in [0, 1] at every reset (used for training, so the agent learns to act
        from any state). Evaluation and the perfect-foresight bound use a fixed number (default 0.5).
    action_levels : fraction of max_power for each action (+ charge, - discharge)
    episode_hours : episode length in hours; None runs a whole block of the split
    allow_firm_charging : whether the battery can charge from spare firm capacity
    discharge_displaces_firm : whether discharge beyond the shortfall replaces firm output
    price_min, price_max, price_exponent : the price formula (see module docstring)
    voll : value of lost load, the cost of one unit of unserved energy, in price units
    wear_cost : cost per unit of energy moved through the battery (charge and discharge each
        count), in price units. An anti-churn degradation term: 1 price unit is about
        $90-100/MWh in real day-ahead prices, so 0.1 is about $9-10 per MWh moved, the low end
        of published energy-throughput degradation costs (about $17-50/MWh of throughput).
    observation_features : which FEATURE_BOUNDS keys the agent sees, in order
    data_path : CSV to load; defaults to data/<region>_norm.csv

    reset() options
    ---------------
    {"block": i}   start at the beginning of contiguous block i
    {"start": row} start at a specific row of the split
    {"soc": f}     override the starting state of charge
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        region: str = "CISO",
        split: str = "train",
        battery_capacity: float = 2.0,
        max_power: float = 0.5,
        efficiency: float = 0.85,
        initial_soc: float | str = 0.5,
        action_levels: tuple[float, ...] = DEFAULT_ACTION_LEVELS,
        episode_hours: int | None = 168,
        allow_firm_charging: bool = True,
        discharge_displaces_firm: bool = True,
        price_min: float = 0.2,
        price_max: float = 1.0,
        price_exponent: float = 2.0,
        voll: float = 100.0,
        wear_cost: float = 0.1,
        observation_features: tuple[str, ...] = DEFAULT_FEATURES,
        data_path: str | Path | None = None,
    ):
        super().__init__()
        _check_arguments(region, split, battery_capacity, max_power, efficiency,
                         initial_soc, action_levels, observation_features)

        # Battery
        self.region = REGION_NAMES[region]
        self.split = split
        self.battery_capacity = float(battery_capacity)
        self.max_power = float(max_power)
        self.efficiency = float(efficiency)
        self.eta = float(np.sqrt(efficiency))  # one-way efficiency
        self.initial_soc = initial_soc if initial_soc == "random" else float(initial_soc)

        # Decisions and costs
        self.action_levels = tuple(float(level) for level in action_levels)
        self.episode_hours = episode_hours
        self.allow_firm_charging = bool(allow_firm_charging)
        self.discharge_displaces_firm = bool(discharge_displaces_firm)
        self.price_min = float(price_min)
        self.price_max = float(price_max)
        if self.price_max > FEATURE_BOUNDS["price"][1]:
            raise ValueError(f"price_max must be at most {FEATURE_BOUNDS['price'][1]} (the observation bound)")
        self.price_exponent = float(price_exponent)
        self.voll = float(voll)
        self.wear_cost = float(wear_cost)
        self.observation_features = tuple(observation_features)

        data = self._load_split(data_path, split)
        self.hour_split = data["split"].to_numpy()  # "train" / "val" / "test" label of every row
        self._compute_grid(data)
        self._compute_time_features(data)
        self._find_blocks()

        self.action_space = spaces.Discrete(len(self.action_levels))
        self.observation_space = spaces.Box(
            low=np.array([FEATURE_BOUNDS[f][0] for f in self.observation_features], dtype=np.float32),
            high=np.array([FEATURE_BOUNDS[f][1] for f in self.observation_features], dtype=np.float32),
            dtype=np.float32,
        )

        self.current_step = 0  # row of the split the agent is deciding for
        self._end = 0          # row where the current episode stops
        self.energy = 0.0      # stored energy, same units as battery_capacity

    # ---------------------------------------------------------- setup helpers

    def _load_split(self, data_path, split) -> pd.DataFrame:
        """Read the region's data and keep only the requested split."""
        path = Path(data_path) if data_path else DATA_DIR / f"{self.region}_norm.csv"
        data = pd.read_csv(path, index_col="Interval Start", parse_dates=True)
        missing = {"demand", "solar", "wind", "firm_cap", "local_hour", "split"} - set(data.columns)
        if missing:
            raise ValueError(f"{path.name} is missing {sorted(missing)}. The environment needs the "
                             "normalized files from prepare_region.ipynb (data/<region>_norm.csv), "
                             "not the raw or filled downloads.")

        if split == "all":
            keep = np.ones(len(data), dtype=bool)
        else:
            keep = (data["split"] == split).to_numpy()

        if not keep.any():
            raise ValueError(f"no rows in split {split!r} of {path.name}")
        return data.loc[keep]

    def _compute_grid(self, data: pd.DataFrame) -> None:
        """Hourly supply and demand before the battery acts, plus the price."""
        self.timestamps = data.index
        self.demand = data["demand"].to_numpy(dtype=np.float64)
        self.solar = data["solar"].to_numpy(dtype=np.float64)
        self.wind = data["wind"].to_numpy(dtype=np.float64)
        self.firm_cap = float(data["firm_cap"].iloc[0])

        renewables = self.solar + self.wind
        demand_after_renewables = np.clip(self.demand - renewables, 0.0, None)

        self.surplus = np.clip(renewables - self.demand, 0.0, None)        # free energy to store
        self.firm_used = np.minimum(demand_after_renewables, self.firm_cap)
        self.headroom = self.firm_cap - self.firm_used                     # spare firm capacity
        self.shortfall = demand_after_renewables - self.firm_used          # unserved with no battery
        self.margin = renewables + self.firm_cap - self.demand

        self.price = np.where(self.surplus > 0, 0.0, self.marginal_price(self.firm_used))

    def marginal_price(self, firm_output):
        """Price of the last unit of firm output (the merit-order curve)."""
        return self.price_min + (self.price_max - self.price_min) * (np.asarray(firm_output) / self.firm_cap) ** self.price_exponent

    def firm_cost(self, firm_output):
        """Total cost of producing `firm_output` units: the area under marginal_price from 0."""
        x = np.asarray(firm_output)
        e = self.price_exponent
        return self.price_min * x + (self.price_max - self.price_min) * x ** (e + 1) / ((e + 1) * self.firm_cap ** e)

    def _compute_time_features(self, data: pd.DataFrame) -> None:
        """Local hour of day and day of year, as points on a circle."""
        hour_angle = 2 * np.pi * data["local_hour"].to_numpy() / 24
        self.hour_sin = np.sin(hour_angle)
        self.hour_cos = np.cos(hour_angle)

        local_time = data.index.tz_convert(REGION_TIMEZONES[self.region])
        day_angle = 2 * np.pi * (local_time.dayofyear.to_numpy() - 1) / 365.25
        self.doy_sin = np.sin(day_angle)
        self.doy_cos = np.cos(day_angle)

    def _find_blocks(self) -> None:
        """Split rows into runs of consecutive hours, so episodes never jump in time."""
        # Compare Timedeltas, not raw integers: pandas 3 may store times in us rather than ns
        gaps = np.flatnonzero(self.timestamps[1:] - self.timestamps[:-1] != ONE_HOUR) + 1
        starts = np.r_[0, gaps]
        ends = np.r_[gaps, len(self.timestamps)]
        self.blocks = list(zip(starts.tolist(), ends.tolist()))

        if self.episode_hours is None:
            return
        # Every row where a full-length episode can start without crossing a gap
        valid = [np.arange(start, end - self.episode_hours + 1)
                 for start, end in self.blocks if end - start >= self.episode_hours]
        if not valid:
            longest = max(end - start for start, end in self.blocks)
            raise ValueError(f"episode_hours={self.episode_hours} is longer than every {self.split} block "
                             f"(longest: {longest} hours). Use a shorter episode or episode_hours=None.")
        self._valid_starts = np.concatenate(valid)

    # ---------------------------------------------------------------- helpers

    @property
    def soc(self) -> float:
        """State of charge, 0 (empty) to 1 (full)."""
        return self.energy / self.battery_capacity

    @property
    def idle_action(self) -> int:
        return int(np.argmin(np.abs(self.action_levels)))

    @property
    def full_charge_action(self) -> int:
        return int(np.argmax(self.action_levels))

    @property
    def full_discharge_action(self) -> int:
        return int(np.argmin(self.action_levels))

    def _block_end(self, row: int) -> int:
        return next(end for start, end in self.blocks if start <= row < end)

    def _observation(self) -> np.ndarray:
        t = min(self.current_step, self._end - 1)  # after the last step, repeat the final hour
        values = {
            "soc": self.soc,
            "demand": self.demand[t],
            "solar": self.solar[t],
            "wind": self.wind[t],
            "price": self.price[t],
            "margin": self.margin[t],
            "firm_cap": self.firm_cap,
            "hour_sin": self.hour_sin[t],
            "hour_cos": self.hour_cos[t],
            "doy_sin": self.doy_sin[t],
            "doy_cos": self.doy_cos[t],
        }
        return np.array([values[f] for f in self.observation_features], dtype=np.float32)

    # ---------------------------------------------------------------- gym API

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        if "block" in options:
            start, block_end = self.blocks[options["block"]]
        elif "start" in options:
            start = int(options["start"])
            block_end = self._block_end(start)
        elif self.episode_hours is None:
            start, block_end = self.blocks[self.np_random.integers(len(self.blocks))]
        else:
            start = int(self.np_random.choice(self._valid_starts))
            block_end = self._block_end(start)

        self.current_step = start
        if self.episode_hours is None:
            self._end = block_end
        else:
            self._end = min(start + self.episode_hours, block_end)
        if "soc" in options:
            soc = float(options["soc"])
        elif self.initial_soc == "random":
            soc = float(self.np_random.uniform(0.0, 1.0))
        else:
            soc = self.initial_soc
        self.energy = self.battery_capacity * soc
        return self._observation(), {"timestamp": self.timestamps[start]}

    def step(self, action):
        if self.current_step >= self._end:
            raise RuntimeError("Episode is over; call reset() first")
        if not self.action_space.contains(int(action)):
            raise ValueError(f"invalid action {action}")

        t = self.current_step
        level = self.action_levels[int(action)]

        if level > 0:
            flows = self._charge(t, request=level * self.max_power)
        elif level < 0:
            flows = self._discharge(t, request=-level * self.max_power)
        else:
            flows = HourFlows()

        unserved = self.shortfall[t] - flows.discharge_shortfall
        energy_cost = self._energy_cost(t, flows)
        reward = -(unserved + (energy_cost + self.wear_cost * (flows.charged + flows.discharged)) / self.voll)

        self.current_step += 1
        terminated = False                         # the grid never "ends"
        truncated = self.current_step >= self._end  # episodes stop on a time limit
        info = self._info(t, level, flows, unserved, energy_cost)
        return self._observation(), float(reward), terminated, truncated, info

    # ------------------------------------------------------- one hour of physics

    def _charge(self, t: int, request: float) -> HourFlows:
        """Store free renewable surplus first, then buy from spare firm capacity."""
        room = (self.battery_capacity - self.energy) / self.eta  # grid-side energy that fits
        flows = HourFlows()

        flows.charge_renewable = min(request, self.surplus[t], room)
        if self.allow_firm_charging:
            still_wanted = request - flows.charge_renewable
            still_fits = room - flows.charge_renewable
            flows.charge_firm = min(still_wanted, self.headroom[t], still_fits)

        self.energy = min(self.battery_capacity, self.energy + flows.charged * self.eta)
        return flows

    def _discharge(self, t: int, request: float) -> HourFlows:
        """Cover the shortfall first, then replace firm output."""
        deliverable = self.energy * self.eta
        flows = HourFlows()

        flows.discharge_shortfall = min(request, self.shortfall[t], deliverable)
        if self.discharge_displaces_firm:
            still_wanted = request - flows.discharge_shortfall
            still_available = deliverable - flows.discharge_shortfall
            flows.discharge_displace = min(still_wanted, self.firm_used[t], still_available)

        self.energy = max(0.0, self.energy - flows.discharged / self.eta)
        return flows

    def _energy_cost(self, t: int, flows: HourFlows) -> float:
        """Change in total firm cost caused by the battery: positive when it buys, negative when it displaces."""
        before = self.firm_used[t]
        after = before - flows.discharge_displace + flows.charge_firm
        return float(self.firm_cost(after) - self.firm_cost(before))

    def _info(self, t, level, flows, unserved, energy_cost) -> dict:
        return {
            # Valerie's keys
            "unserved_energy": float(unserved),
            "grid_charge": float(flows.charged),
            "grid_discharge": float(flows.discharged),
            "soc": self.soc,
            # breakdown
            "timestamp": self.timestamps[t],
            "action_level": level,
            "demand": float(self.demand[t]),
            "shortfall_before_battery": float(self.shortfall[t]),
            "price": float(self.price[t]),
            "charge_renewable": float(flows.charge_renewable),
            "charge_firm": float(flows.charge_firm),
            "discharge_shortfall": float(flows.discharge_shortfall),
            "discharge_displace": float(flows.discharge_displace),
            "energy_cost": float(energy_cost),
            "spilled": float(self.surplus[t] - flows.charge_renewable),
        }


def _check_arguments(region, split, battery_capacity, max_power, efficiency,
                     initial_soc, action_levels, observation_features) -> None:
    if region not in REGION_NAMES:
        raise ValueError(f"region must be one of {sorted(REGION_NAMES)}, got {region!r}")
    if split not in SPLITS:
        raise ValueError(f"split must be train, val, test or all, got {split!r}")
    if battery_capacity <= 0 or max_power <= 0:
        raise ValueError("battery_capacity and max_power must be positive")
    if not 0 < efficiency <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    if initial_soc != "random" and not 0 <= float(initial_soc) <= 1:
        raise ValueError('initial_soc must be in [0, 1] or "random"')
    if not action_levels or any(abs(level) > 1 for level in action_levels):
        raise ValueError("action_levels must be non-empty fractions in [-1, 1]")
    unknown = set(observation_features) - set(FEATURE_BOUNDS)
    if unknown:
        raise ValueError(f"unknown observation features: {sorted(unknown)}")


# -------------------------------------------------------------------- baselines

Policy = Callable[[np.ndarray, BatteryEnv], int]


def no_battery_policy(obs: np.ndarray, env: BatteryEnv) -> int:
    """Never use the battery."""
    return env.idle_action


def rule_based_policy(obs: np.ndarray, env: BatteryEnv) -> int:
    """Valerie's test policy: discharge on a shortfall, charge on a renewable surplus, else idle.

    It ignores prices. With allow_firm_charging=True, a full charge in a surplus hour
    also buys from spare firm capacity when the surplus is smaller than max_power.
    """
    t = env.current_step
    if env.shortfall[t] > 0:
        return env.full_discharge_action
    if env.surplus[t] > 0:
        return env.full_charge_action
    return env.idle_action


# ------------------------------------------------------------------- evaluation

SPLIT_NAMES = ("train", "val", "test")


def _metrics(env: BatteryEnv, rows: np.ndarray, totals: dict, region: str, split: str) -> dict:
    """Report the accumulated totals for the hours `rows` of `env`."""
    unserved = totals["unserved"]
    shortfall_without_battery = float(env.shortfall[rows].sum())
    pct_removed = max(0.0, 100 * (1 - unserved / shortfall_without_battery)) if shortfall_without_battery > 0 else 0.0
    return {
        "region": env.region,
        "split": split,
        "hours": int(len(rows)),
        "unserved": unserved,
        "unserved_pct": 100 * unserved / float(env.demand[rows].sum()),  # unserved energy as % of demand
        "unserved_hours": totals["unserved_hours"],
        "pct_of_shortfall_removed": pct_removed,
        "energy_cost": totals["energy_cost"],
        "total_reward": totals["total_reward"],
        "firm_energy_bought": totals["firm_bought"],
        "throughput": totals["charged"] + totals["discharged"],
        "full_cycles": totals["discharged"] / env.eta / env.battery_capacity,
    }


def _new_totals() -> dict:
    return dict(unserved=0.0, energy_cost=0.0, total_reward=0.0, charged=0.0, discharged=0.0,
                firm_bought=0.0, unserved_hours=0)


def _add(totals: dict, reward: float, info: dict) -> None:
    totals["unserved"] += info["unserved_energy"]
    totals["energy_cost"] += info["energy_cost"]
    totals["total_reward"] += reward
    totals["charged"] += info["grid_charge"]
    totals["discharged"] += info["grid_discharge"]
    totals["firm_bought"] += info["charge_firm"]
    if info["unserved_energy"] > 1e-12:
        totals["unserved_hours"] += 1


def evaluate_splits(policy: Policy, region: str, **env_kwargs) -> dict:
    """Run `policy(obs, env)` once through every hour of the data and score each split separately.

    One unbroken run from the first hour to the last, with no resets between splits or months:
    the battery enters each validation or test week with whatever charge its own behavior on the
    preceding days left it, and nothing ends at a block boundary. The starting state of charge
    (initial_soc, default 0.5) applies once, at the first hour of the data. Each split's metrics
    add up only the hours that belong to it. Returns {"train": {...}, "val": {...}, "test": {...}}.
    """
    env = BatteryEnv(region=region, split="all", episode_hours=None, **env_kwargs)
    totals = {name: _new_totals() for name in SPLIT_NAMES}
    soc = None
    for block in range(len(env.blocks)):  # the full data is one block unless it has gaps
        options = {"block": block} if soc is None else {"block": block, "soc": soc}
        obs, _ = env.reset(options=options)
        done = False
        while not done:
            t = env.current_step
            obs, reward, terminated, truncated, info = env.step(policy(obs, env))
            _add(totals[env.hour_split[t]], reward, info)
            done = terminated or truncated
        soc = env.soc  # carry the charge across a gap in the data, if there is one
    return {name: _metrics(env, np.flatnonzero(env.hour_split == name), totals[name], region, name)
            for name in SPLIT_NAMES}


def evaluate(policy: Policy, region: str, split: str = "test", mode: str = "continuous", **env_kwargs) -> dict:
    """Score `policy(obs, env)` on one split and report the metrics.

    mode="continuous" (default): one unbroken run through all the data, scored on this split's
        hours only (see evaluate_splits). This is the main evaluation.
    mode="blocks": each contiguous block of the split is a separate episode starting at
        initial_soc (0.5), with nothing before or after it. Faster, but every block starts with
        free stored energy and ends without consequences.

    For a Stable-Baselines3 model:
        evaluate(lambda obs, env: int(model.predict(obs, deterministic=True)[0]), "CISO")
    """
    if mode == "continuous":
        return evaluate_splits(policy, region, **env_kwargs)[split]
    if mode != "blocks":
        raise ValueError('mode must be "continuous" or "blocks"')

    env = BatteryEnv(region=region, split=split, episode_hours=None, **env_kwargs)
    totals = _new_totals()
    for block in range(len(env.blocks)):
        obs, _ = env.reset(options={"block": block})
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs, env))
            _add(totals, reward, info)
            done = terminated or truncated
    return _metrics(env, np.arange(len(env.demand)), totals, region, split)
