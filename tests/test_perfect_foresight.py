"""Checks for perfect_foresight.py. Run with:  python -m pytest test_perfect_foresight.py

Kept separate from test_battery_env.py so the env tests run without the LP code. Each five-year
plan takes about a minute or two to solve, so these tests use CAISO only (about 4 minutes); ERCOT
was checked the same way when the plan was written.
"""

import numpy as np

from battery_env import BatteryEnv, evaluate_splits, no_battery_policy, rule_based_policy
from perfect_foresight import perfect_foresight_plan, perfect_foresight_splits

REGION = "CISO"
SPLITS = ("train", "val", "test")
LEGACY = dict(action_levels=(1.0, 0.0, -1.0), allow_firm_charging=False,
              discharge_displaces_firm=False, wear_cost=0.0)


def test_simple_rule_optimal_under_original_rules():
    # Charging only from surplus and discharging only into shortfalls, the simple rule is optimal.
    # With ties broken earliest-first, the plan matches it split by split, not just in total.
    rule = evaluate_splits(rule_based_policy, REGION, **LEGACY)
    best = perfect_foresight_splits(REGION, **LEGACY)
    for name in SPLITS:
        assert np.isclose(rule[name]["unserved"], best[name]["unserved"], atol=1e-5), name


def test_best_case_beats_baselines_and_costs_are_one_sided():
    best = perfect_foresight_splits(REGION)
    for policy in (no_battery_policy, rule_based_policy):
        scores = evaluate_splits(policy, REGION)
        for name in SPLITS:
            assert best[name]["total_reward"] >= scores[name]["total_reward"], (policy.__name__, name)
    for name in SPLITS:
        # Tangent-line cost may only be optimistic (at or below the exact cost), and only slightly
        gap = best[name]["energy_cost_exact"] - best[name]["energy_cost"]
        assert -1e-6 <= gap <= 0.01 * abs(best[name]["energy_cost_exact"]), (name, gap)


def test_plan_obeys_battery_physics():
    env = BatteryEnv(REGION, "all", episode_hours=None)
    plan = perfect_foresight_plan(REGION)
    assert len(plan) == len(env.demand)
    assert plan["soc_end"].between(-1e-6, 1 + 1e-6).all()
    charge = plan["charge_renewable"] + plan["charge_firm"]
    discharge = plan["discharge_shortfall"] + plan["discharge_displace"]
    assert (charge <= env.max_power + 1e-6).all() and (discharge <= env.max_power + 1e-6).all()
    # Stored energy follows the env's efficiency rule hour by hour, from the starting charge
    stored = env.battery_capacity * env.initial_soc + np.cumsum(env.eta * charge - discharge / env.eta)
    assert np.allclose(stored, plan["soc_end"] * env.battery_capacity, atol=1e-5)
    # Doing nothing costs nothing: hours with no firm purchase or displacement have zero cost
    idle = (plan["charge_firm"] < 1e-9) & (plan["discharge_displace"] < 1e-9)
    assert np.allclose(plan.loc[idle, "energy_cost"], 0.0, atol=1e-7)
