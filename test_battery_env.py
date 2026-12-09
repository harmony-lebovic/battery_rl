"""Checks for battery_env.py. Run with:  python test_battery_env.py   (or pytest)

Carries over Valerie's checks (Gymnasium env checker, energy balance) and adds
checks for the normalized data, the train/val/test split, firm charging, prices
and the reward.
"""

import json

from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

from battery_env import BatteryEnv, evaluate, no_battery_policy, rule_based_policy
from perfect_foresight import perfect_foresight_bound

REGIONS = ("CISO", "ERCO")
FILES = {"CISO": "caiso", "ERCO": "ercot"}
TIMEZONES = {"CISO": "America/Los_Angeles", "ERCO": "America/Chicago"}
SPLITS = ("train", "val", "test")
DATA_DIR = Path(__file__).resolve().parent / "data"


def load_norm(region):
    return pd.read_csv(DATA_DIR / f"{FILES[region]}_norm.csv", index_col="Interval Start", parse_dates=True)


def test_gymnasium_checker():
    for region in REGIONS:
        for split in ("train", "test"):
            check_env(BatteryEnv(region, split), skip_render_check=True)
        check_env(BatteryEnv(region, "val", episode_hours=120), skip_render_check=True)
        check_env(BatteryEnv(region, "test", action_levels=(1.0, 0.0, -1.0)), skip_render_check=True)


def test_splits_follow_local_calendar_days():
    # Days 1-16 of each local month are train, 17-21 val, 22+ test (prepare_region.ipynb)
    settings = json.load(open(DATA_DIR / "normalization_params.json"))["settings"]
    for region in REGIONS:
        norm = load_norm(region)
        day = norm.index.tz_convert(TIMEZONES[region]).day
        expected = np.where(day >= settings["test_start_day"], "test",
                            np.where(day >= settings["val_start_day"], "val", "train"))
        assert (norm["split"].to_numpy() == expected).all(), region
        assert set(norm["split"]) == set(SPLITS), region
        # local_hour agrees with the timestamps after the CAISO shift
        assert (norm["local_hour"].to_numpy() == norm.index.tz_convert(TIMEZONES[region]).hour).all(), region


def test_normalizer_fit_on_training_days_only():
    # Renewables supply exactly RENEWABLE_SHARE of training demand, and firm capacity is the
    # FIRM_QUANTILE of training residual demand; neither uses val or test days.
    settings = json.load(open(DATA_DIR / "normalization_params.json"))["settings"]
    for region in REGIONS:
        train = load_norm(region).query("split == 'train'")
        share = (train["solar"] + train["wind"]).sum() / train["demand"].sum()
        assert np.isclose(share, settings["renewable_share"]), (region, share)
        firm = (train["demand"] - train["solar"] - train["wind"]).quantile(settings["firm_quantile"])
        assert np.isclose(firm, train["firm_cap"].iloc[0]), (region, firm)
        assert np.isclose(train["demand"].mean(), 1.0), region


def test_one_block_per_month_and_split():
    # Five years of data -> 60 contiguous blocks per split. Guards against treating every
    # hour as its own block (pandas 3 stores timestamps in microseconds, not nanoseconds).
    for region in REGIONS:
        for split in SPLITS:
            env = BatteryEnv(region, split, episode_hours=None)
            assert len(env.blocks) == 60, (region, split, len(env.blocks))
        val = BatteryEnv(region, "val", episode_hours=None)
        assert all(end - start == 120 for start, end in val.blocks), region  # no DST change on days 17-21


def test_val_needs_short_episodes():
    try:
        BatteryEnv("CISO", "val")  # default episode_hours=168 > 120-hour val blocks
    except ValueError as error:
        assert "episode_hours" in str(error)
        return
    raise AssertionError("expected a ValueError for 168-hour episodes on 120-hour val blocks")


def test_no_battery_matches_harmony_baseline():
    # Unserved energy with no battery must match prepare_region.ipynb's unserved_nobatt
    for region in REGIONS:
        norm = load_norm(region)
        for split in SPLITS:
            part = norm[norm["split"] == split]
            expected = 100 * part["unserved_nobatt"].clip(lower=0).sum() / part["demand"].sum()
            got = evaluate(no_battery_policy, region, split)["neue_pct"]
            assert np.isclose(got, expected), (region, split, got, expected)


def test_original_rules_reproduce_known_results():
    # The original rules: three actions, charging only from renewable surplus, discharge
    # only into a shortfall, no wear cost. Under these rules the simple rule is optimal: it
    # matches the perfect-foresight LP to 3 decimals in every region and split (checked in
    # test_simple_rule_optimal_under_original_rules). With capacity 2.0, power 0.5 and 85%
    # round-trip efficiency it removes this % of the shortfall (train / val / test):
    #   CAISO 75.085 / 98.526 / 98.143    ERCOT 45.115 / 55.545 / 37.168
    legacy = dict(action_levels=(1.0, 0.0, -1.0), allow_firm_charging=False,
                  discharge_displaces_firm=False, wear_cost=0.0)
    expected = {("CISO", "train"): 75.085, ("CISO", "val"): 98.526, ("CISO", "test"): 98.143,
                ("ERCO", "train"): 45.115, ("ERCO", "val"): 55.545, ("ERCO", "test"): 37.168}
    for (region, split), pct in expected.items():
        got = evaluate(rule_based_policy, region, split, **legacy)["pct_of_shortfall_removed"]
        assert abs(got - pct) < 1e-3, (region, split, got)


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


def test_firm_cost_is_area_under_the_price_curve():
    env = BatteryEnv("CISO", "train")
    x = np.linspace(0, env.firm_cap, 2001)
    area = np.concatenate([[0], np.cumsum(np.diff(x) * (env.marginal_price(x[1:]) + env.marginal_price(x[:-1])) / 2)])
    assert np.allclose(env.firm_cost(x), area, atol=1e-6)
    # Diminishing returns: displacing twice as much saves less than twice as much
    full = env.firm_cap
    one, two = env.firm_cost(full) - env.firm_cost(full - 0.2), env.firm_cost(full) - env.firm_cost(full - 0.4)
    assert two < 2 * one


def test_energy_cost_is_change_in_firm_cost():
    env = BatteryEnv("CISO", "train", episode_hours=None)
    rng = np.random.default_rng(1)
    for _ in range(2000):
        t = int(rng.integers(len(env.demand)))
        env.reset(options={"start": t, "soc": float(rng.uniform())})
        _, _, _, _, info = env.step(int(rng.integers(env.action_space.n)))
        after = env.firm_used[t] - info["discharge_displace"] + info["charge_firm"]
        assert -1e-12 <= after <= env.firm_cap + 1e-12
        assert np.isclose(info["energy_cost"], env.firm_cost(after) - env.firm_cost(env.firm_used[t]))


def test_energy_balance_and_limits_under_random_actions():
    rng = np.random.default_rng(0)
    for region in REGIONS:
        env = BatteryEnv(region, "train", episode_hours=None)
        for b in range(len(env.blocks)):
            env.reset(options={"block": b})
            start_energy, energy_in, energy_out, done = env.energy, 0.0, 0.0, False
            while not done:
                t = env.current_step
                _, reward, terminated, truncated, info = env.step(rng.integers(env.action_space.n))
                energy_in += info["grid_charge"]
                energy_out += info["grid_discharge"]
                # Valerie's check, per hour: shortfall = battery output to shortfall + unserved
                assert np.isclose(info["shortfall_before_battery"],
                                  info["discharge_shortfall"] + info["unserved_energy"])
                # limits
                assert -1e-9 <= env.energy <= env.battery_capacity + 1e-9
                assert info["grid_charge"] <= env.max_power + 1e-12
                assert info["grid_discharge"] <= env.max_power + 1e-12
                assert info["charge_firm"] <= env.headroom[t] + 1e-12          # only spare firm capacity
                assert info["charge_renewable"] <= env.surplus[t] + 1e-12
                assert info["discharge_displace"] <= env.firm_used[t] + 1e-12
                # reward is exactly the documented cost
                cost = info["energy_cost"] + env.wear_cost * (info["grid_charge"] + info["grid_discharge"])
                assert np.isclose(reward, -(info["unserved_energy"] + cost / env.voll))
                done = terminated or truncated
            assert np.isclose(start_energy + energy_in * env.eta - energy_out / env.eta, env.energy)


def test_prices():
    for region in REGIONS:
        env = BatteryEnv(region, "train")
        assert np.all(env.price[env.surplus > 0] == 0)
        tight = env.surplus == 0
        assert np.all((env.price[tight] >= env.price_min - 1e-12) & (env.price[tight] <= env.price_max + 1e-12))
        assert np.all(env.price[env.shortfall > 0] == env.price_max)


def test_filled_downloads_give_a_clear_error():
    try:
        BatteryEnv("CISO", data_path=DATA_DIR / "caiso_filled_2021_2025.csv")
    except ValueError as error:
        assert "prepare_region" in str(error)
        return
    raise AssertionError("expected a ValueError pointing to prepare_region.ipynb")


def test_valerie_action_order():
    # 0 = charge, 1 = idle, 2 = discharge with three levels, as in her notebook
    env = BatteryEnv("CISO", "train", action_levels=(1.0, 0.0, -1.0))
    assert (env.full_charge_action, env.idle_action, env.full_discharge_action) == (0, 1, 2)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
    print(f"\nAll {len(tests)} checks passed.")
