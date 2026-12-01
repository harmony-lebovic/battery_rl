"""Checks for battery_env.py. Run with:  python test_battery_env.py   (or pytest)

Carries over Valerie's checks (Gymnasium env checker, energy balance) and adds
checks for the normalized data, firm charging, prices and the reward.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

from battery_env import BatteryEnv, evaluate, no_battery_policy, rule_based_policy

REGIONS = ("CISO", "ERCO")
DATA_DIR = Path(__file__).resolve().parent / "data"


def test_gymnasium_checker():
    for region in REGIONS:
        for split in ("train", "test"):
            check_env(BatteryEnv(region, split), skip_render_check=True)
        check_env(BatteryEnv(region, "test", action_levels=(1.0, 0.0, -1.0)), skip_render_check=True)


def test_val_split_needs_multiyear_data():
    try:
        BatteryEnv("CISO", "val")
    except ValueError:
        return
    raise AssertionError("expected a ValueError for a val split on one year of data")


def test_no_battery_matches_harmony_baseline():
    # Unserved energy with no battery must match prepare_region.ipynb's unserved_nobatt
    for region, name in (("CISO", "caiso"), ("ERCO", "ercot")):
        norm = pd.read_csv(DATA_DIR / f"{name}_norm.csv")
        for split in ("train", "test"):
            part = norm[norm["is_test"] == (split == "test")]
            expected = 100 * part["unserved_nobatt"].clip(lower=0).sum() / part["demand"].sum()
            got = evaluate(no_battery_policy, region, split)["neue_pct"]
            assert np.isclose(got, expected), (region, split, got, expected)


def test_original_rules_reproduce_known_results():
    # The original rules: three actions, charging only from renewable surplus, discharge
    # only into a shortfall, no wear cost. Under these rules the simple rule is optimal
    # (checked against a perfect-foresight linear program). With capacity 2.0 and power 0.5
    # it removes CAISO 93.412 / 97.167 % and ERCOT 48.534 / 45.423 % of the shortfall.
    legacy = dict(action_levels=(1.0, 0.0, -1.0), allow_firm_charging=False,
                  discharge_displaces_firm=False, wear_cost=0.0)
    expected = {("CISO", "train"): 93.412, ("CISO", "test"): 97.167,
                ("ERCO", "train"): 48.534, ("ERCO", "test"): 45.423}
    for (region, split), pct in expected.items():
        got = evaluate(rule_based_policy, region, split, **legacy)["pct_of_shortfall_removed"]
        assert abs(got - pct) < 1e-3, (region, split, got)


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
