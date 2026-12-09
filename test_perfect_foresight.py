"""Checks for perfect_foresight.py. Run with:  python -m pytest test_perfect_foresight.py

Kept separate from test_battery_env.py so the env tests run without the LP code.
"""

import numpy as np

from battery_env import evaluate, no_battery_policy, rule_based_policy
from perfect_foresight import perfect_foresight_bound

REGIONS = ("CISO", "ERCO")


def test_simple_rule_optimal_under_original_rules():
    legacy = dict(action_levels=(1.0, 0.0, -1.0), allow_firm_charging=False,
                  discharge_displaces_firm=False, wear_cost=0.0)
    for region in REGIONS:
        rule = evaluate(rule_based_policy, region, "val", **legacy)["unserved"]
        bound = perfect_foresight_bound(region, "val", **legacy)["unserved"]
        assert np.isclose(rule, bound, atol=1e-6), (region, rule, bound)


def test_perfect_foresight_is_an_upper_bound():
    # Default rules: the LP must score at least as well as every policy, and its tangent-line
    # cost may only be optimistic (at or below the exact cost of its own plan), and only slightly.
    for region in REGIONS:
        bound = perfect_foresight_bound(region, "val")
        for policy in (no_battery_policy, rule_based_policy):
            assert bound["total_reward"] >= evaluate(policy, region, "val")["total_reward"], region
        gap = bound["energy_cost_exact"] - bound["energy_cost"]
        assert -1e-6 <= gap <= 0.01 * abs(bound["energy_cost_exact"]), (region, gap)
