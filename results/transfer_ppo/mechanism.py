"""Mechanism test: fine-tune each CAISO PPO source on 6 quiet vs 6 shortfall-rich ERCOT months
(same steps and learning rate as the main grid), checkpoint every 4 PPO updates, and score each
checkpoint in one continuous ERCOT rollout."""
import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")
REPO = "/home/claude/harmony-lebovic/battery_rl"
OUT = "/home/claude/transfer_run/mechanism"
sys.path.insert(0, REPO)
import os; os.chdir(REPO)

MONTH_SETS = {"quiet": [202103, 202104, 202105, 202111, 202112, 202204],
              "rich": [202106, 202108, 202109, 202207, 202208, 202209]}
CHUNK = 4 * 8 * 1024          # four PPO updates
N_CHUNKS = 10                 # 327,680 steps, about one stage of the main grid

def run(seed, set_name):
    import torch; torch.set_num_threads(1)
    import pandas as pd
    import transfer as T, train_ppo
    path = f"{OUT}/{set_name}_seed{seed}.csv"
    if os.path.exists(path):
        return f"skip {set_name} seed {seed}"
    src = T.Source.from_run(train_ppo.RESULTS_DIR / train_ppo.PPOConfig(seed=seed, gamma=0.9).name)
    months = MONTH_SETS[set_name]
    env = T._train_env(src, months)
    model = T._make_agent(src, T.TransferConfig("finetune", seed, lr_scale=1.0), env)
    kw = T._eval_kwargs(src)
    refs = T.references(kw)
    rule_val = T.summarize(refs["simple rule"], refs["simple rule"].split == "val")["total_reward"]
    best_val = T.summarize(refs["best case"], refs["best case"].split == "val")["total_reward"]
    rows, t0 = [], time.time()
    for k in range(N_CHUNKS + 1):
        if k:
            model.learn(total_timesteps=CHUNK, reset_num_timesteps=False)
        frame = T.continuous_rollout(T.greedy_policy(model), T.TARGET, **kw)
        sc = T.score_on(frame, kw)
        own = T.summarize(frame, T.val_mask(frame, months))
        allv = T.summarize(frame, (frame.split == "val").to_numpy())
        rows.append({"set": set_name, "seed": seed, "step": k * CHUNK,
                     "test_gap": sc["test"]["gap_closed"], "stress_gap": sc["stress"]["gap_closed"],
                     "test_soc_short": sc["test"]["soc_at_shortfall_start"],
                     "test_energy_cost": sc["test"]["energy_cost"], "test_unserved": sc["test"]["unserved"],
                     "ownval_reward": own["total_reward"], "ownval_unserved": own["unserved"],
                     "allval_reward": allv["total_reward"],
                     "allval_gap": (allv["total_reward"] - rule_val) / (best_val - rule_val)})
    pd.DataFrame(rows).to_csv(path, index=False)
    return f"done {set_name} seed {seed} ({(time.time()-t0)/60:.1f} min): test gap {rows[0]['test_gap']:.3f} -> {rows[-1]['test_gap']:.3f}"

if __name__ == "__main__":
    jobs = [(s, n) for s in range(5) for n in ("quiet", "rich")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for msg in pool.map(run, *zip(*jobs)):
            print(time.strftime("%H:%M:%S"), msg, flush=True)
    print("ALL DONE", flush=True)
