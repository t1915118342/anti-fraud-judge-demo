# Anti-Fraud Judge — Hybrid Data Version

This folder contains a revised version of the Anti-Fraud Judge analytics package that combines:

- a real transaction-level case pool from the Kaggle-style `fraudTrain.csv` dataset, and
- simulated institution-level and dispute-operations layers where no public data exists.

The original source files in `Downloads/Chrome` were not edited. Everything here is a new parallel version.

## Files

| File | Purpose |
|---|---|
| `analytics_hybrid.py` | Reproducible Python script for the hybrid analytics design |
| `AntiFraudJudge_Final_Report_Hybrid.txt` | Revised final report text |
| `AntiFraudJudge_Technical_Appendix_Hybrid.txt` | Revised technical appendix text |
| `radar_hybrid.png` | Module F segment-profile radar chart |
| `costrisk_hybrid.png` | Hybrid threshold cost curve |
| `sensitivity_hybrid.png` | Sensitivity heatmap for `τ*` |
| `stats_hybrid.txt` | Key numeric outputs used in the report |

## What Changed

The new design keeps the logic of the original project but changes the data strategy:

- `Module F — Segmentation` stays simulated because the Kaggle transaction dataset has no issuer / processor / BPO / automation / compliance variables.
- `Module E — Threshold + Experimentation` now uses real transaction patterns from `fraudTrain.csv` to generate the case pool and risk features.
- Operational handling times, routing costs, and fraud-loss consequences remain simulated because those dispute-operations variables are not public in the dataset.

In short, the new version is:

`real transaction layer + simulated operating layer`

## Requirements

- Python 3.10+
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`

Install if needed:

```bash
pip install numpy pandas scikit-learn matplotlib
```

## Dataset Path

By default the script reads:

```text
/Users/tzx/Downloads/Chrome/archive/fraudTrain.csv
```

If you want to point to a different copy, set:

```bash
AFJ_DATASET_PATH=/path/to/fraudTrain.csv python3 analytics_hybrid.py
```

## How to Run

From this folder:

```bash
python3 analytics_hybrid.py
```

Expected outputs:

- console summary of the segment ranking and hybrid threshold results
- `radar_hybrid.png`
- `costrisk_hybrid.png`
- `sensitivity_hybrid.png`
- `stats_hybrid.txt`

## Expected Headline Results

The exact numbers are deterministic because the script is seeded.

Approximate outputs:

```text
PAIN RANKING:
  Compliance-Driven BPOs: $0.17M pain index
  High-Volume Processors: $0.09M pain index
  Stretched Mid-Market Issuers: $0.04M pain index
  Small Community Banks: $0.01M pain index

KAGGLE CASE POOL:
  1,296,675 rows | 0.58% fraud rate
  983 cards | 693 merchants | 14 categories | 51 states

Risk proxy AUC (temporal holdout): 0.857
A/B handling time reduction: 6.04 min (95% CI 5.59-6.52)
Optimal launch threshold: τ* = 0.76 | $473 vs $510 baseline per 100 cases (7.3% lower)
SENSITIVITY: τ* stays in [0.70, 0.80] across 61% of the ±30% scale grid
  τ* range: [0.76, 0.87]
SENSITIVITY: BPO remains top-ranked in 100% of 200 ±30% shock trials
DONE
```

## Method Overview

### Module F — Segmentation

Unchanged from the original logic:

- 400 simulated institutions
- 4 latent archetypes
- pain index = `cost_per_case × dispute_volume × (1 - automation_level) × compliance_pressure`
- output decision: launch to BPOs first

### Module E — Hybrid Threshold Design

1. Read the public transaction dataset.
2. Engineer realistic case features:
   - amount
   - card-to-merchant distance
   - night-transaction flag
   - age
   - card transaction history proxy
   - merchant/category/state fraud-rate priors
3. Fit a simple fraud-risk proxy on a temporal training window.
4. Score a temporal holdout set and convert those scores into a 0–1 triage ranking.
5. Evaluate launch thresholds `τ` on the real case pool.
6. Simulate the missing operational layer:
   - handling time
   - escalation burden
   - unresolved fraud exposure
7. Select the cost-minimizing threshold.

## Reproducibility Notes

- The script no longer writes to `/home/claude/...`; all outputs are written to the current folder.
- `MPLCONFIGDIR` is set automatically to a writable temp directory to avoid the matplotlib cache error from the original environment.
- The script uses deterministic random seeds.

## Citation Note

This version now cites the dataset explicitly as:

`kartik2112. Credit Card Transactions Fraud Detection Dataset. Kaggle. https://www.kaggle.com/datasets/kartik2112/fraud-detection/data`

The local analysis still reads the CSV file at `/Users/tzx/Downloads/Chrome/archive/fraudTrain.csv`, but the report and appendix now use the exact public source name and URL.
