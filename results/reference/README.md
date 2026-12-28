# Reference results

Tables produced by `bash experiments/reproduce.sh` with the default configuration on the Nezha dataset (101
incidents; OB: OnlineBoutique, TT-D1 and TT-D2: the two TrainTicket collection days). Accuracies are fractions
in [0, 1]. A rerun with the same package versions reproduces the EviRCA and baseline tables exactly; DC-Causal-RCA
is trained with a fixed seed but can vary slightly across PyTorch versions and thread counts.

| file | content |
|------|---------|
| `evirca_ranks.csv` | per-incident rank of the root cause, top-ranked service, inner-service hits and Nezha's official ranks |
| `baselines_ranks.csv`, `dc_causal_ranks.csv` | per-incident ranks of the re-implemented baselines |
| `main_table.csv` | AC@1, AC@3, AC@5, Avg@5 and MRR per method and subset |
| `inner_service.csv` | AIS@k of EviRCA and Nezha |
| `per_type.csv` | AC@1 per fault type |
| `significance.csv` | exact McNemar test (AC@1) and Wilcoxon signed-rank test (reciprocal rank) against EviRCA |
| `ac1_ci.csv` | bootstrap confidence intervals of the AC@1 of EviRCA |
| `ablation_reasoning.csv` | reasoning ablations and evidence restricted to one or two agents |
| `sensitivity.csv` | one-at-a-time parameter sensitivity |
| `graph_perturbation.csv` | removed or spurious dependency edges (five seeds) |
| `robustness.csv` | missing modalities, trace sampling, alarm shifts, calibration ablations |
| `baselines_without_traces.csv` | baselines with the traces of every incident removed |
| `distractor.csv` | temporally implausible distractor evidence, with and without temporal constraints |
| `selective_aurc.csv`, `selective_sgr.csv`, `selective_conformal.csv` | selective prediction |
| `confidence_features.csv` | confidence features per incident |
| `faithfulness.csv`, `efficiency.csv` | evidence faithfulness and running time |

`figures/` contains the figures drawn from these tables by `evirca figures`.
