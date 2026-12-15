"""Perfect-foresight best case for battery_env, solved as one linear program over all the data.

The LP knows every hour from the first to the last (five years) and plans the battery's energy
flows to maximize the env's total reward over that whole span, as one unbroken run:

    reward = -( unserved + (energy_cost + wear_cost * energy_moved) / voll )
    energy_cost = C(firm output after the battery) - C(firm output before)

Each split's result adds up the plan's hours that belong to that split, exactly as
battery_env.evaluate() (continuous mode) does for a policy. So the battery enters every
validation or test week with the charge the plan left it, and no week ends with a reason to
empty the battery; the plan's only start (initial_soc, default 0.5) and end are the first and
last hours of the data.

It uses the same physics as BatteryEnv: renewable-surplus and spare-firm charging, discharge
to the shortfall and to firm output, one-way efficiency sqrt(round-trip), power and capacity
limits.

What the number means
---------------------
* Over all hours together, no policy in the env can beat it: the LP sees the future, may use
  any power level (not just the env's action levels) and any split between surplus and firm,
  and its firm cost is never above the true cost (tangent lines, below). The plan is solved in
  rolling windows (below), which matched one single five-year solve when checked.
* Many plans can share the best five-year total. When stored energy cannot cover every
  shortfall, it does not matter to the total which one goes uncovered, so a solver would pick
  among them arbitrarily and a split's number would depend on that pick. The tie is broken in
  a second solve: holding the total at its best value (to within TOTAL_TOLERANCE), serve
  shortfalls as early as possible, as an operator would (maximize the sum over hours of
  (1 - t / T) * discharge to shortfall), and then keep as much energy stored as possible
  (KEEP_CHARGED, a much smaller weight). The second part matters in rolling windows: charging
  that costs nothing (e.g. from free surplus with no wear cost) looks pointless to a window that
  sees no shortfall ahead, but a full battery is better prepared for what lies beyond it. This
  is neutral between splits (favoring the scored split instead would let the plan move unserved
  energy onto other splits, which no policy can do). The second solve uses the interior-point method, because the default simplex
  method can stall on such nearly-tied problems; if it fails or runs past
  TIE_BREAK_TIME_LIMIT, that window keeps its first-solve plan (same total) and a warning
  is issued.
* For one split on its own this is the best continuous operator's result on those hours, not a
  strict ceiling: a policy could in principle score a little higher on one split by doing
  worse on the others. Policies cannot target splits (they never observe which split an hour
  belongs to), so in practice it is the ceiling to compare against.

The firm cost curve C is convex (it bends upward), which an LP cannot hold directly. Each
hour's cost is a variable that must lie on or above N_TANGENTS tangent lines of C, plus one more
touching C at that hour's own firm output (so doing nothing costs exactly nothing). Tangent lines
of a convex curve lie on or below it, so the LP sees costs at most equal to the true ones (with
25 lines, at most 0.08% low); the gap is reported as energy_cost_exact - energy_cost.

Rolling windows
---------------
One LP over all five years with the tie-break would be very slow, so the plan is solved in
windows: each solve sees WINDOW_HOURS (30 days) plus LOOKAHEAD_HOURS (7 days) ahead, keeps the
first 30 days, and passes the stored energy on to the next window. The look-ahead means no
window plans as if the world ended at its edge; a battery holding two hours of average demand
gains nothing from planning further ahead. On CAISO the rolling plan's five-year reward matched
a single five-year solve to four decimals.

Notation (used in _solve_window)
-------------------------
All energies are in the env's units (1.0 = average hourly demand on training days), measured
on the grid side, one value per hour.

Decision variables, chosen by the LP:
    cr   charge from renewables: free solar/wind surplus stored        (env info: charge_renewable)
    cf   charge from firm: energy bought from spare firm capacity      (env info: charge_firm)
    ds   discharge to shortfall: covers demand that would go unserved  (env info: discharge_shortfall)
    dd   discharge displacing firm: replaces firm output               (env info: discharge_displace)
    z    total firm cost after the battery acts, C(firm_used + cf - dd)
    e    energy stored at the end of the hour

Hourly inputs from the env (fixed):
    surplus      renewables - demand when positive; upper limit on cr
    headroom     firm capacity not in use; upper limit on cf
    shortfall    demand unmet before the battery acts; upper limit on ds
    firm_used    firm output before the battery acts; upper limit on dd
    cost_before  C(firm_used), total firm cost before the battery acts

Settings:
    T     hours in the data           P     max_power (grid side)       cap   battery_capacity
    eta   one-way efficiency          e0    energy stored at the start  voll  value of lost load
    w     wear_cost per unit moved

Building blocks:
    c                  objective weights, one per variable (the LP minimizes; minimizing cost = maximizing reward)
    A_eq, b_eq         energy balance each hour: e_t = e_(t-1) + eta * (cr + cf) - (ds + dd) / eta, with e_(-1) = e0
    power              rows summing cr + cf (charging) and ds + dd (discharging) each hour, capped at P
    points/slopes/values, cut_rows/cut_rhs
                       N_TANGENTS tangent lines of C (point, marginal price, total cost), plus each
                       hour's own tangent at firm_used, and the constraints that keep z on or
                       above every line
    A_ub, b_ub         all "<=" constraints: power limits and tangents
    bounds             each variable's own limits (0 <= cr <= surplus, 0 <= e <= cap, ...);
                       z is bounded only by the tangents
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

from battery_env import SPLIT_NAMES, BatteryEnv

N_TANGENTS = 25
TOTAL_TOLERANCE = 1e-7  # second solve may give up this share of the best total to break ties (see docstring)
WINDOW_HOURS = 720      # each solve commits to 30 days ...
LOOKAHEAD_HOURS = 168   # ... while seeing 7 more days ahead (see docstring)
TIE_BREAK_TIME_LIMIT = 60  # seconds; a tie-break that takes longer falls back to the solve-1 plan
KEEP_CHARGED = 1e-3        # tie-break weight on stored energy, well below the earliest-first weights
_PLANS: dict = {}  # solved plans, keyed by region and env settings (a solve takes about a minute)


def _solve_window(env: BatteryEnv, a: int, b: int, e_start: float, tie_break: bool = True) -> np.ndarray:
    """Best plan for rows a..b-1 starting with e_start stored, ties broken earliest-first.

    tie_break=False skips the second solve (used to check the rolling plan against one big solve).

    Returns the variables as a (6, b - a) array: cr, cf, ds, dd, z, e.
    """
    T = b - a
    P, cap, eta, voll, w = env.max_power, env.battery_capacity, env.eta, env.voll, env.wear_cost
    surplus, headroom, shortfall, firm_used = (x[a:b] for x in (env.surplus, env.headroom, env.shortfall, env.firm_used))
    max_firm_buy = headroom if env.allow_firm_charging else np.zeros(T)
    max_displace = firm_used if env.discharge_displaces_firm else np.zeros(T)
    cost_before = env.firm_cost(firm_used)

    # Variable order: cr, cf, ds, dd, z, e (T each).
    # Minimize sum(-ds) + sum(z - cost_before + w * (cr + cf + ds + dd)) / voll
    # (unserved = shortfall - ds; the constant terms are added back afterwards).
    c = np.r_[np.full(T, w), np.full(T, w), np.full(T, w - voll), np.full(T, w), np.ones(T), np.zeros(T)] / voll

    eye, zero = sp.identity(T, format="csr"), sp.csr_matrix((T, T))
    step = (sp.identity(T) - sp.eye(T, k=-1)).tocsr()  # (e_t - e_(t-1)) for every hour
    A_eq = sp.hstack([-eta * eye, -eta * eye, eye / eta, eye / eta, zero, step], format="csr")
    b_eq = np.zeros(T)
    b_eq[0] = e_start

    power = sp.vstack([sp.hstack([eye, eye, zero, zero, zero, zero]),
                       sp.hstack([zero, zero, eye, eye, zero, zero])])
    # Tangent cuts: z_t >= C(u) + price(u) * (firm_after_t - u), firm_after_t = firm_used_t + cf_t - dd_t
    #   <=>  price(u) * cf_t - price(u) * dd_t - z_t <= -C(u) - price(u) * (firm_used_t - u)
    points = np.linspace(0.0, env.firm_cap, N_TANGENTS)
    slopes, values = env.marginal_price(points), env.firm_cost(points)
    cut_rows, cut_rhs = [], []
    for u, slope, value in zip(points, slopes, values):
        cut_rows.append(sp.hstack([zero, slope * eye, zero, -slope * eye, -eye, zero]))
        cut_rhs.append(-value - slope * (firm_used - u))
    # Each hour's own tangent, at firm_used_t: z_t >= C(f_t) + price(f_t) * (cf_t - dd_t)
    own_slope = sp.diags(env.marginal_price(firm_used))
    cut_rows.append(sp.hstack([zero, own_slope, zero, -own_slope, -eye, zero]))
    cut_rhs.append(-cost_before)
    A_ub = sp.vstack([power, *cut_rows], format="csr")
    b_ub = np.concatenate([np.full(2 * T, P), *cut_rhs])

    bounds = np.column_stack([
        np.zeros(6 * T),
        np.r_[surplus, max_firm_buy, shortfall, max_displace, np.full(T, np.inf), np.full(T, cap)],
    ])
    bounds[4 * T:5 * T, 0] = -np.inf  # z has no bounds of its own

    # Solve 1: the best total for the window.
    best = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if best.status != 0:
        raise RuntimeError(f"LP failed on rows {a}-{b}: {best.message}")
    if not tie_break:
        return best.x.reshape(6, T)
    # Solve 2: among plans within TOTAL_TOLERANCE of that total, serve shortfalls earliest.
    earliest = np.zeros(6 * T)
    earliest[2 * T:3 * T] = -(1 - np.arange(T) / T)  # minimize minus the time-weighted discharge to shortfall
    earliest[5 * T:] = -KEEP_CHARGED / T              # then prefer more stored energy (ready for what lies beyond)
    limit = best.fun + TOTAL_TOLERANCE * max(1.0, abs(best.fun))
    # Interior point: the default simplex method can stall on this nearly-tied problem.
    result = linprog(earliest, A_ub=sp.vstack([A_ub, sp.csr_matrix(c)], format="csr"),
                     b_ub=np.r_[b_ub, limit], A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ipm",
                     options={"time_limit": TIE_BREAK_TIME_LIMIT})
    if result.status != 0:
        # Solve 1's plan is just as good in total; only the choice among ties is lost for this window.
        warnings.warn(f"tie-break failed on rows {a}-{b} ({result.message}); keeping the solve-1 plan")
        return best.x.reshape(6, T)
    return result.x.reshape(6, T)


def _solve(env: BatteryEnv) -> pd.DataFrame:
    """Plan the whole span of `env` window by window and return the plan, one row per hour."""
    if len(env.blocks) != 1:
        raise ValueError("the data has gaps; the continuous plan needs one unbroken span")
    if env.initial_soc == "random":
        raise ValueError('the plan needs a fixed starting state of charge, not initial_soc="random"')
    T = len(env.demand)
    cap, w, voll = env.battery_capacity, env.wear_cost, env.voll
    plan = np.zeros((6, T))
    e_start = cap * env.initial_soc
    for a in range(0, T, WINDOW_HOURS):
        keep = min(a + WINDOW_HOURS, T)                       # rows this window commits to
        x = _solve_window(env, a, min(keep + LOOKAHEAD_HOURS, T), e_start)
        plan[:, a:keep] = x[:, :keep - a]
        e_start = plan[5, keep - 1]                           # carry the stored energy forward
    cr, cf, ds, dd, z, e = plan  # the chosen flows, hour by hour

    cost_before = env.firm_cost(env.firm_used)
    unserved = env.shortfall - ds
    moved = cr + cf + ds + dd
    energy_cost = z - cost_before
    energy_cost_exact = env.firm_cost(env.firm_used + cf - dd) - cost_before
    reward = -(unserved + (energy_cost + w * moved) / voll)
    return pd.DataFrame({"split": env.hour_split, "demand": env.demand, "shortfall": env.shortfall,
                         "charge_renewable": cr, "charge_firm": cf, "discharge_shortfall": ds,
                         "discharge_displace": dd, "soc_end": e / cap, "unserved": unserved,
                         "throughput": moved, "energy_cost": energy_cost,
                         "energy_cost_exact": energy_cost_exact, "reward": reward},
                        index=env.timestamps)


def perfect_foresight_plan(region: str, **env_kwargs) -> pd.DataFrame:
    """The five-year best-case plan, one row per hour (solved once per region and settings, then reused)."""
    key = (region, repr(sorted(env_kwargs.items())))
    if key not in _PLANS:
        _PLANS[key] = _solve(BatteryEnv(region, "all", episode_hours=None, **env_kwargs))
    return _PLANS[key]


def perfect_foresight_bound(region: str, split: str = "val", **env_kwargs) -> dict:
    """Best-case totals for one split, comparable to battery_env.evaluate()."""
    plan = perfect_foresight_plan(region, **env_kwargs)
    hours = plan[plan["split"] == split]
    unserved = float(hours["unserved"].sum())
    return {"region": region, "split": split, "hours": len(hours),
            "unserved": unserved,
            "unserved_pct": 100 * unserved / float(hours["demand"].sum()),
            "energy_cost": float(hours["energy_cost"].sum()),
            "energy_cost_exact": float(hours["energy_cost_exact"].sum()),
            "throughput": float(hours["throughput"].sum()),
            "total_reward": float(hours["reward"].sum()),
            "plan_total_reward": float(plan["reward"].sum())}  # whole five years


def perfect_foresight_splits(region: str, splits=SPLIT_NAMES, **env_kwargs) -> dict:
    """Best-case totals for each split, comparable to battery_env.evaluate_splits() (one solve, reused)."""
    return {name: perfect_foresight_bound(region, name, **env_kwargs) for name in splits}
