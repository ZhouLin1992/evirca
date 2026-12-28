"""Command-line interface: ``evirca <command> [options]``."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _config(path):
    from .config import EviRCAConfig
    return EviRCAConfig.load(path) if path else EviRCAConfig()


def _digest(cfg) -> str:
    import hashlib
    import json
    return hashlib.sha1(json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode()).hexdigest()[:10]


def _dataset(cache):
    from .datasets import PreparedNezha
    return PreparedNezha(cache)


def cmd_prepare(a):
    from .datasets import NezhaDataset
    ds = NezhaDataset(a.data, metric_time_source=a.metric_time)
    ds.prepare(a.cache, systems=tuple(a.systems), workers=a.workers, log=_log)


def cmd_run(a):
    import pandas as pd

    from .experiments import main
    from .experiments.common import by_subset, cached_evidence, write
    ds = _dataset(a.cache)
    cfg = _config(a.config)
    tag = "base" if a.config is None else "config_" + _digest(cfg)
    ev = main.evirca_ranks(ds, cached_evidence(ds, a.out, tag, cfg, log=_log), cfg)
    write(ev, a.out, "evirca_ranks.csv", _log)
    table = pd.DataFrame(by_subset(ev, "EviRCA"))
    write(table, a.out, "evirca_summary.csv", _log)
    print(table.round(3).to_string(index=False))


def cmd_diagnose(a):
    from .pipeline import EviRCA
    from .report import evidence_report, to_json, to_markdown
    ds = _dataset(a.cache)
    inc = ds.incident(a.incident)
    G = ds.graph(inc.system)
    d = EviRCA(_config(a.config)).diagnose(inc, G, ds.reference_for(inc))
    gt = {"root": inc.root_cause, "fault": inc.fault_type, "indicator": inc.indicator}
    rep = evidence_report(d, G, ground_truth=gt)
    print(to_markdown(rep) if a.format == "md" else to_json(rep))


def cmd_baselines(a):
    import pandas as pd

    from .experiments.common import by_subset, write
    from .runner import baseline_ranks
    ds = _dataset(a.cache)
    bl = baseline_ranks(ds, methods=a.methods or None)
    write(bl, a.out, "baselines_ranks.csv", _log)
    rows = []
    for m, x in bl.groupby("method", sort=False):
        rows += [r for r in by_subset(x, m, key="method") if r["subset"] == "ALL"]
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def cmd_experiments(a):
    from .experiments import ablation, faithfulness, main, robustness, selective
    ds = _dataset(a.cache)
    suite = {"main": main, "faithfulness": faithfulness, "selective": selective, "ablation": ablation,
             "robustness": robustness}
    for name in a.only or list(suite):
        t = time.time()
        suite[name].run(ds, a.out, log=_log)
        _log(f"{name} finished in {time.time() - t:.0f} s")


def cmd_dc_causal(a):
    import pandas as pd
    import torch

    from .baselines.dc_causal import DCCausalConfig, run_nezha
    from .experiments.common import write
    torch.set_num_threads(a.threads)
    ds = _dataset(a.cache)
    cfg = DCCausalConfig()
    frames = [run_nezha(a.data, s, ds.graph(s), seeds=tuple(a.seeds), config=cfg, log=_log) for s in a.systems]
    df = pd.concat(frames, ignore_index=True)
    out = Path(a.out) / "dc_causal_ranks.csv"
    if out.exists() and a.append:
        old = pd.read_csv(out)
        df = pd.concat([old[~old.system.isin(a.systems)], df], ignore_index=True)
    write(df, a.out, "dc_causal_ranks.csv", _log)
    for (s, seed), g in df.groupby(["system", "seed"]):
        r = g["rank"].values
        _log(f"{s} seed {seed}: AC@1 {(r <= 1).mean():.3f}  AC@3 {(r <= 3).mean():.3f}  AC@5 {(r <= 5).mean():.3f}")


def cmd_figures(a):
    from .experiments import figures
    ds = _dataset(a.cache) if a.cache else None
    figures.run(a.results, a.out, dataset=ds, case=a.case, case_services=a.case_services, log=_log)


def cmd_demo(a):
    import pandas as pd

    from .experiments.common import by_subset
    from .pipeline import EviRCA
    from .report import evidence_report, to_markdown
    from .runner import add_indicator_hits, baseline_ranks, perceive_all, reason_all
    from .synthetic import make_dataset
    ds = make_dataset(a.incidents, seed=a.seed)
    _log(f"synthetic dataset with {len(ds)} incidents")
    ev = perceive_all(ds)
    df = add_indicator_hits(reason_all(ds, ev, keep_diagnoses=True), ds)
    print(df[["id", "root", "ftype", "rank", "top"]].to_string(index=False))
    rows = [r for r in by_subset(df, "EviRCA", key="method") if r["subset"] == "ALL"]
    bl = baseline_ranks(ds)
    for m, x in bl.groupby("method", sort=False):
        rows += [r for r in by_subset(x, m, key="method") if r["subset"] == "ALL"]
    print()
    print(pd.DataFrame(rows)[["method", "AC@1", "AC@3", "MRR"]].round(3).to_string(index=False))
    first = df.iloc[0]
    inc = ds.incident(first["id"])
    d = EviRCA().reason(ev[first["id"]], ds.graph(inc.system))
    print()
    print(to_markdown(evidence_report(d, ds.graph(inc.system),
                                      ground_truth={"root": inc.root_cause, "fault": inc.fault_type})))


def cmd_config(a):
    import yaml

    from .config import EviRCAConfig
    print(yaml.safe_dump(EviRCAConfig().to_dict(), sort_keys=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evirca", description="Evidence-grounded multi-agent root cause analysis.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("prepare", help="pre-process the Nezha dataset into a cache")
    s.add_argument("--data", required=True, help="checkout of the Nezha repository")
    s.add_argument("--cache", required=True, help="output directory")
    s.add_argument("--systems", nargs="+", default=["TT", "OB"])
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--metric-time", choices=["text", "numeric"], default="text",
                   help="source of metric timestamps (default: the Time column)")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("run", help="diagnose all incidents of a prepared dataset")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", default="results")
    s.add_argument("--config", help="YAML or JSON configuration file")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("diagnose", help="diagnose one incident and print its evidence report")
    s.add_argument("--cache", required=True)
    s.add_argument("--incident", required=True)
    s.add_argument("--config")
    s.add_argument("--format", choices=["md", "json"], default="md")
    s.set_defaults(fn=cmd_diagnose)

    s = sub.add_parser("baselines", help="run the re-implemented baselines")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", default="results")
    s.add_argument("--methods", nargs="*")
    s.set_defaults(fn=cmd_baselines)

    s = sub.add_parser("experiments", help="run the experiment suite")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", default="results")
    s.add_argument("--only", nargs="*", choices=["main", "faithfulness", "selective", "ablation", "robustness"])
    s.set_defaults(fn=cmd_experiments)

    s = sub.add_parser("dc-causal", help="train and evaluate the DC-Causal-RCA baseline (needs the neural extra)")
    s.add_argument("--data", required=True, help="checkout of the Nezha repository")
    s.add_argument("--cache", required=True, help="prepared cache (for the dependency graphs)")
    s.add_argument("--systems", nargs="+", default=["OB", "TT"])
    s.add_argument("--seeds", nargs="+", type=int, default=[42])
    s.add_argument("--threads", type=int, default=2)
    s.add_argument("--out", default="results")
    s.add_argument("--append", action="store_true", help="keep results of other systems in the output file")
    s.set_defaults(fn=cmd_dc_causal)

    s = sub.add_parser("figures", help="draw the figures from the result tables")
    s.add_argument("--results", default="results")
    s.add_argument("--out", default="figures")
    s.add_argument("--cache", help="prepared cache, needed for the case-study figure")
    s.add_argument("--case", help="incident id of the case-study figure")
    s.add_argument("--case-services", nargs="*")
    s.set_defaults(fn=cmd_figures)

    s = sub.add_parser("demo", help="end-to-end run on synthetic incidents (no download needed)")
    s.add_argument("--incidents", type=int, default=9)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("config", help="print the default configuration as YAML")
    s.set_defaults(fn=cmd_config)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
