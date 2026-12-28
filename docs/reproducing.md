# Reproducing the experiments

## 1. Data

Clone the Nezha repository, which contains the OnlineBoutique and TrainTicket fault cases (metrics, logs and traces
of 101 incidents on four collection days, about 3 GB):

```bash
git clone https://github.com/IntelligentDDS/Nezha.git
```

## 2. Pre-processing

```bash
evirca prepare --data Nezha --cache cache/nezha --workers 2
```

This writes one compressed file per incident, the reference statistics of every collection day, the dependency
graphs (OnlineBoutique: 10 services and 13 call edges; TrainTicket: 28 services and 55 call edges) and Nezha's
official per-incident ranks parsed from the result logs of its repository. Metric timestamps are read from the
`Time` column of the metric files.

## 3. Experiments

```bash
evirca experiments --cache cache/nezha --out results
```

| file | content |
|------|---------|
| `evirca_ranks.csv` | rank of the true root cause and inner-service hits per incident |
| `baselines_ranks.csv` | ranks of the re-implemented baselines |
| `main_table.csv` | AC@1, AC@3, AC@5, Avg@5 and MRR per method and subset |
| `inner_service.csv`, `per_type.csv` | inner-service accuracy and accuracy per fault type |
| `significance.csv`, `ac1_ci.csv` | McNemar and Wilcoxon tests, bootstrap intervals |
| `ablation_reasoning.csv`, `sensitivity.csv`, `graph_perturbation.csv` | reasoning ablations and sensitivity |
| `robustness.csv`, `distractor.csv` | missing modalities, trace sampling, alarm shifts, distractor evidence |
| `selective_*.csv`, `confidence_features.csv` | AURC, selection with guaranteed risk, conformal sets |
| `faithfulness.csv`, `efficiency.csv` | sufficiency and comprehensiveness of reports, running time |

The suite caches the perception results under `results/cache`, so ablations and sensitivity runs re-score the
same evidence. The complete suite takes about 20 minutes on two CPU cores.

DC-Causal-RCA is trained with incident-level cross-fitting (five folds) and needs PyTorch:

```bash
pip install -e ".[neural]"
evirca dc-causal --data Nezha --cache cache/nezha --out results
evirca experiments --cache cache/nezha --out results --only main     # adds it to the tables
```

## 4. Figures

```bash
evirca figures --results results --out results/figures --cache cache/nezha \
    --case OB_2022-08-22_043603 --case-services cartservice checkoutservice frontend
```

`experiments/reproduce.sh` runs all steps. The tables obtained with the default configuration are in
`results/reference`.
