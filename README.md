# From Sunshine to Wind: Can Reinforcement Learning Policies Transfer Across Power Grids?

CS 138 (Reinforcement Learning), Tufts University, Fall 2026
Valerie Kholzineva, Harmony Lebovic, Jack Gibbs

A battery dispatch policy is trained with reinforcement learning on a solar-heavy, California-like grid
(CISO) and moved to a wind-heavy, Texas-like grid (ERCO). We ask how well it works with no retraining
(zero-shot), and whether fine-tuning it on Texas data beats training a new agent from scratch as that data
arrives month by month. The objective is, in priority order, to minimize unserved energy and then cost.

> Naming: the report and slides call the regions **CISO** and **ERCO** (their EIA balancing-authority
> codes). Code, file names and notebooks use the older names **CAISO** and **ERCOT** for the same regions.

## Main results

All numbers are on test days, as mean over five seeds. *Gap closed* runs from a simple rule (0%) to a
perfect-foresight plan (100%), in total undiscounted reward.

| | Gap closed | Report |
|---|---|---|
| PPO on CISO (home grid) | 65.7% | Table 3 |
| DQN on CISO (home grid) | 48.8% | Table 3 |
| CISO PPO policy on ERCO, no retraining (zero-shot) | 33.9% | Table 4 |
| Fine-tuned on ERCO, after 12 months of data | 17.2% | Table 4 |
| Trained from scratch on ERCO, after 12 months | 28.6% | Table 4 |
| Fine-tuned / scratch after 60 months | 41.3% / 47.1% | Table 4 |

Fine-tuning slips because the first ERCO months (spring 2021) have no shortfalls: with only cost and wear to
learn from, the policy learns to keep the battery empty. Fine-tuning on six shortfall-rich months instead
raises the zero-shot policy to 42.2%; six months without shortfall drop it to the no-battery level (Table 5).

## Repository layout

```
battery_env.py           Gymnasium environment: firm capacity, price curve, 9 action levels, reward,
                         continuous five-year evaluation (evaluate_splits)
perfect_foresight.py     Perfect-foresight benchmark (linear program in rolling windows)
train.py                 DQN training with validation checkpoints; shared scoring and log format
train_ppo.py             PPO training, scored the same way as DQN
transfer.py              Staged transfer: zero-shot, then fine-tuned vs. scratch agents as ERCO months arrive
fetch_data.py            Downloads hourly EIA-930 demand, solar and wind (optional day-ahead prices, unused)

prepare_region.ipynb     Cleaning, CISO timestamp shift, train/validation/test split, normalization,
                         firm capacity (writes data/*_norm.csv)
ppo_experiment.ipynb     PPO vs. DQN on CISO (report Section 4.2, Table 3, Figures 1-2)
transfer_experiment.ipynb  Transfer experiment (report Section 4.3, Table 4, Figure 3)

data/                    Raw, gap-filled and normalized hourly data for both regions, 2021-2025
results/transfer_ppo/    Saved results and figure scripts for Tables 4-5 and Figures 3-4
preliminary_dqn/         Preliminary DQN transfer on an earlier, simplified environment (Section 4.1, Table 2)
figures/                 Report figures; figures/animations/ has three short videos made from the results
tests/                   Unit tests (pytest)
archive/                 Earlier work not used in the report: the first data pipeline and environment
                         prototype, and a discount-factor sweep under a previous environment version
```

The modules at the top level are imported by the notebooks and tests, so run notebooks from the repo folder.
Notebooks in `preliminary_dqn/` and `archive/` are kept with their saved outputs; they expect the folder
layout they were written in and may not re-run as they are.

## System and installation

Developed and tested on Windows (Anaconda, Python 3.12) and Linux (Python 3.12). Everything runs on a
CPU; no GPU is needed. Package versions are pinned in `requirements.txt`.

```bash
conda create -n battery-rl python=3.12
conda activate battery-rl
python -m pip install -r requirements.txt pytest
python -m pytest           # 36 unit tests, about 15 minutes on a laptop CPU
```

Without Anaconda, a virtual environment works the same way:
`python -m venv .venv`, activate it, then the `pip install` line above.

To download the data again, put your free API keys in `eia_authentication.env` in the repo folder
(ignored by git):

```
EIA_API_KEY=...            # https://www.eia.gov/opendata/register.php
GRIDSTATUS_API_KEY=...     # only needed for the optional price data
```

then run `python fetch_data.py --skip-prices` and `prepare_region.ipynb`. The processed data is already in
`data/`, so this step is optional.

## Reproducing the results

The `.py` files are importable modules; the experiments are run from the notebooks.

1. **Environment and data:** `prepare_region.ipynb` writes `data/caiso_norm.csv`, `data/ercot_norm.csv` and
   `data/normalization_params.json`. Splits: days 1–16 of each month train, 17–21 validation, 22+ test.
2. **PPO vs. DQN on CISO:** `ppo_experiment.ipynb` (5 seeds × 1M steps each).
3. **Transfer:** `transfer_experiment.ipynb` loads the CISO PPO policies from their run folders and runs the
   staged experiment (stages of 1, 3, 6, 12, 24 and 60 months, 333,333 steps per stage, 5 paired seeds).
4. **Shortfall-light follow-up:** code in `results/transfer_ppo/mechanism.py`, figures from `mechanism_figure.py` and `transfer_ppo_figure.py`.

Training runs write model checkpoints and logs to `results/`, which git ignores except for the summary
results listed above.

## References

Data: U.S. Energy Information Administration, Hourly Electric Grid Monitor (Form EIA-930), via the
[`gridstatus`](https://github.com/gridstatus/gridstatus) library. Full references are in the report.
