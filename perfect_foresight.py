"""Perfect-foresight upper bound for battery_env, solved as a linear program.

For each contiguous block of a split, the LP knows every future hour and picks
charge and discharge amounts to maximize the env's total reward:

    reward = -( unserved + (energy_cost + wear_cost * energy_moved) / voll )
    energy_cost = C(firm output after the battery) - C(firm output before)

It uses the same physics as BatteryEnv: renewable-surplus and spare-firm charging,
discharge to the shortfall and to firm output, one-way efficiency sqrt(round-trip),
power and capacity limits, and the same starting state of charge.

Why it is an upper bound (no policy in the env can do better):
* Power can take any value up to max_power, not just the env's action levels, and
  the LP may even charge and discharge in the same hour.
* The firm cost curve C is convex (it bends upward), which an LP cannot hold directly.
  Each hour's cost is a variable that must lie on or above N_TANGENTS tangent lines of
  C. Tangent lines of a convex curve lie on or below it, so the LP sees costs at most
  equal to the true ones; the gap is reported as energy_cost_exact - energy_cost.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from battery_env import BatteryEnv

N_TANGENTS = 25


def _solve_block(env: BatteryEnv, a: int, b: int) -> dict:
    T = b - a
    P, cap, eta, voll, w = env.max_power, env.battery_capacity, env.eta, env.voll, env.wear_cost
    surplus, headroom, shortfall, firm_used = (x[a:b] for x in (env.surplus, env.headroom, env.shortfall, env.firm_used))
    max_firm_buy = headroom if env.allow_firm_charging else np.zeros(T)
    max_displace = firm_used if env.discharge_displaces_firm else np.zeros(T)
    cost_before = env.firm_cost(firm_used)

    # Variables, T each: charge from surplus (cr), charge from firm (cf), discharge to shortfall (ds),
    # discharge displacing firm (dd), firm cost after the battery (z).
    # Minimize sum(-ds) + sum(z - cost_before + w * (cr + cf + ds + dd)) / voll
    # (unserved = shortfall - ds; the constant total shortfall is added back afterwards).
    c = np.r_[np.full(T, w), np.full(T, w), np.full(T, w - voll), np.full(T, w), np.ones(T)] / voll

    cumulative = sp.csr_matrix(np.tril(np.ones((T, T))))
    eye, zero = sp.identity(T, format="csr"), sp.csr_matrix((T, T))
    energy_change = sp.hstack([eta * cumulative, eta * cumulative, -cumulative / eta, -cumulative / eta, zero])
    power = sp.vstack([sp.hstack([eye, eye, zero, zero, zero]), sp.hstack([zero, zero, eye, eye, zero])])

    # Tangent cuts: z_t >= C(u) + price(u) * (firm_after_t - u), firm_after_t = firm_used_t + cf_t - dd_t
    #   <=>  price(u) * cf_t - price(u) * dd_t - z_t <= -C(u) - price(u) * (firm_used_t - u)
    points = np.linspace(0.0, env.firm_cap, N_TANGENTS)
    slopes, values = env.marginal_price(points), env.firm_cost(points)
    cut_rows, cut_rhs = [], []
    for u, slope, value in zip(points, slopes, values):
        cut_rows.append(sp.hstack([zero, slope * eye, zero, -slope * eye, -eye]))
        cut_rhs.append(-value - slope * (firm_used - u))

    if env.initial_soc == "random":
        raise ValueError('the bound needs a fixed starting state of charge, not initial_soc="random"')
    e0 = cap * env.initial_soc
    A_ub = sp.vstack([energy_change, -energy_change, power, *cut_rows], format="csr")
    b_ub = np.concatenate([np.full(T, cap - e0), np.full(T, e0), np.full(2 * T, P), *cut_rhs])
    bounds = ([(0, s) for s in surplus] + [(0, h) for h in max_firm_buy]
              + [(0, s) for s in shortfall] + [(0, f) for f in max_displace] + [(None, None)] * T)

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if result.status != 0:
        raise RuntimeError(f"LP failed on block {a}-{b}: {result.message}")
    cr, cf, ds, dd, z = result.x.reshape(5, T)

    unserved = float(shortfall.sum() - ds.sum())
    throughput = float(cr.sum() + cf.sum() + ds.sum() + dd.sum())
    energy_cost = float((z - cost_before).sum())
    energy_cost_exact = float((env.firm_cost(firm_used + cf - dd) - cost_before).sum())
    return {"unserved": unserved, "energy_cost": energy_cost, "energy_cost_exact": energy_cost_exact,
            "throughput": throughput,
            "total_reward": -(unserved + (energy_cost + w * throughput) / voll)}


def perfect_foresight_bound(region: str, split: str = "val", **env_kwargs) -> dict:
    """Best achievable totals over every block of a split, comparable to battery_env.evaluate()."""
    env = BatteryEnv(region, split, episode_hours=None, **env_kwargs)
    blocks = [_solve_block(env, a, b) for a, b in env.blocks]
    totals = {key: sum(block[key] for block in blocks) for key in blocks[0]}
    totals["unserved_pct"] = 100 * totals["unserved"] / float(env.demand.sum())
    totals["region"], totals["split"] = env.region, split
    return totals
