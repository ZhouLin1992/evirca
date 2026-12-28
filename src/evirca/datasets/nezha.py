"""Adapter for the multimodal RCA dataset released with Nezha (ESEC/FSE 2023): OnlineBoutique and TrainTicket.

Expected layout of ``root`` (a checkout of https://github.com/IntelligentDDS/Nezha)::

    rca_data/<day>/{log,trace,metric}/...      rca_data/<day>/<day>-fault_list.json
    construct_data/<day>/{log,trace}/...       construct_data/root_cause_{hipster,ts}.json
    log/*_result.log                           (official per-case results of Nezha, optional)
"""
from __future__ import annotations

import concurrent.futures
import gzip
import json
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from ..data import Incident, IncidentContext, Reference
from ..reference import metric_null_distributions, window_stats
from ..telemetry import build_graph, prepare_spans

SYSTEMS = {
    "OB": {"name": "OnlineBoutique", "days": ["2022-08-22", "2022-08-23"], "labels": "root_cause_hipster.json",
           "entry": "frontend", "logger_keys": False},
    "TT": {"name": "TrainTicket", "days": ["2023-01-29", "2023-01-30"], "labels": "root_cause_ts.json",
           "entry": "ts-gateway-service", "logger_keys": True},
}
OFFICIAL_RESULTS = {("OB", "service"): "OnlineBoutique_service_result.log",
                    ("TT", "service"): "Trainticket_service_result.log",
                    ("OB", "inner"): "OnlineBoutique_innerservice_result.log",
                    ("TT", "inner"): "Trainticket_innerservice_Result.log"}
METRIC_WINDOW = (420.0, 300.0)     # seconds of pod metrics kept before and after each alarm


def pod_to_service(pod: str) -> str:
    return pod.rsplit("-", 2)[0]


# --------------------------------------------------------------------------------------------- logs
_RE_IDS = re.compile(r"TraceID:\s*\S+\s+SpanID:\s*\S+\s*")
_RE_LOGGER = re.compile(r"\b([A-Za-z_][\w$]*(?:\.[A-Za-z_][\w$]*)*#\d+)\b")
_RE_LEVEL = re.compile(r"\b(INFO|WARN|WARNING|ERROR|DEBUG|FATAL|SEVERE|TRACE)\b")
_MASKS = [(re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"), "<UUID>"),
          (re.compile(r"\S+@\S+"), "<EMAIL>"),
          (re.compile(r"\b[0-9a-f]{12,}\b"), "<HEX>"),
          (re.compile(r"\b[A-Z0-9]{10}\b"), "<ID>"),
          (re.compile(r'"[^"]*"'), "<V>"),
          (re.compile(r"'[^']*'"), "<V>"),
          (re.compile(r"\[[^\]]*\]"), "[<L>]"),
          (re.compile(r"\d+(\.\d+)?"), "<N>")]


def normalise_level(level) -> str:
    level = (level or "info").lower()
    if level.startswith("warn"):
        return "WARN"
    if level in ("error", "fatal", "severe", "critical", "err"):
        return "ERROR"
    return "INFO"


def parse_log_line(raw: str, logger_keys: bool) -> tuple:
    """Level and statement key of one raw log record. With ``logger_keys`` the logger name with line number
    (``Class#line``) is used when present; otherwise a masked message template."""
    try:
        inner = json.loads(raw)["log"]
    except Exception:
        inner = str(raw)
    inner = inner.strip()
    level, msg = None, inner
    if inner.startswith("{"):
        try:
            d = json.loads(inner)
            msg = str(d.get("message", d.get("msg", "")))
            level = d.get("severity", d.get("level"))
            if "http.resp.status" in d and int(d.get("http.resp.status", 200)) >= 500:
                level = "error"
            if "error" in d and not level:
                level = "error"
            if "error" in d:
                msg = msg + " error"
        except Exception:
            pass
    if level is None:
        m = _RE_LEVEL.search(inner[:40])
        level = m.group(1) if m else "info"
    key = None
    if logger_keys:
        m = _RE_LOGGER.search(inner[:120])
        if m:
            key = m.group(1)
    if key is None:
        t = _RE_IDS.sub("", msg)
        t = re.sub(r"^\d\d:\d\d:\d\d\.\d+\s+\w+\s+-?\s*", "", t)
        for r, s in _MASKS:
            t = r.sub(s, t)
        key = " ".join(t.split())[:90]
        if logger_keys:
            key = "MSG:" + key
    return normalise_level(level), key


def load_logs(files, logger_keys: bool):
    frames = []
    for f in files:
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, usecols=["TimeUnixNano", "PodName", "TraceID", "SpanID", "Log"])
        parsed = [parse_log_line(x, logger_keys) for x in df.Log.values]
        frames.append(pd.DataFrame({"t": df.TimeUnixNano.values / 1e9,
                                    "svc": [pod_to_service(p) for p in df.PodName.values],
                                    "trace": df.TraceID.astype(str).values, "span": df.SpanID.astype(str).values,
                                    "level": [p[0] for p in parsed], "key": [p[1] for p in parsed]}))
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True).sort_values("t").reset_index(drop=True)


def load_spans(files):
    frames = [pd.read_csv(f) for f in files if os.path.exists(f)]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True).drop_duplicates("SpanID")
    sp = pd.DataFrame({"trace": df.TraceID.astype(str).values, "span": df.SpanID.astype(str).values,
                       "parent": df.ParentID.astype(str).values,
                       "svc": [pod_to_service(p) for p in df.PodName.values], "op": df.OperationName.astype(str).values,
                       "start": df.StartTimeUnixNano.values / 1e9, "end": df.EndTimeUnixNano.values / 1e9})
    return prepare_spans(sp)


def load_metrics(metric_dir, time_source: str = "numeric") -> dict:
    """Pod metrics of one day as ``service -> DataFrame(timestamp, metrics...)``.

    ``time_source="numeric"`` uses the ``TimeStamp`` column; ``"text"`` parses the ``Time`` column instead,
    which corrects an offset of 2e8 s in the ``TimeStamp`` column of one OnlineBoutique pod (2022-08-22).
    """
    out = {}
    for f in sorted(os.listdir(metric_dir)):
        if not f.endswith("_metric.csv"):
            continue
        df = pd.read_csv(os.path.join(metric_dir, f))
        if time_source == "text":
            ts = pd.to_datetime(df.Time.str.slice(0, 19), utc=True)
            df["TimeStamp"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
        df = df.drop(columns=["Time", "PodName"], errors="ignore").rename(columns={"TimeStamp": "timestamp"})
        out[pod_to_service(f.split("_")[0])] = df.sort_values("timestamp").reset_index(drop=True)
    return out


def _minute_files(inject_time: str) -> list:
    hh, mm = int(inject_time[11:13]), int(inject_time[14:16])
    return [f"{(hh * 60 + mm + k) // 60:02d}_{(hh * 60 + mm + k) % 60:02d}" for k in range(3)]


# --------------------------------------------------------------------------------------------- dataset
@dataclass
class Fault:
    id: str
    system: str
    day: str
    alarm_time: float
    root: str
    fault_type: str
    inject_time: str
    indicator: str = ""


class NezhaDataset:
    """Raw Nezha data. Use :meth:`prepare` once to build a cache that :class:`PreparedNezha` loads quickly."""

    def __init__(self, root, metric_time_source: str = "text"):
        self.root = Path(root)
        self.metric_time_source = metric_time_source

    def faults(self, system: str) -> list:
        cfg = SYSTEMS[system]
        labels = json.load(open(self.root / "construct_data" / cfg["labels"]))
        out = []
        for day in cfg["days"]:
            fl = json.load(open(self.root / "rca_data" / day / f"{day}-fault_list.json"))
            for hour in fl:
                for f in fl[hour]:
                    svc = pod_to_service(f["inject_pod"])
                    out.append(Fault(id=f"{system}_{f['inject_time'].replace(' ', '_').replace(':', '')}",
                                     system=system, day=day,
                                     # the numeric inject_timestamp of TrainTicket is shifted by eight hours
                                     alarm_time=pd.Timestamp(f["inject_time"], tz="UTC").timestamp(),
                                     root=svc, fault_type=f["inject_type"], inject_time=f["inject_time"],
                                     indicator=labels.get(svc, {}).get(f["inject_type"], "")))
        return out

    def day_metrics(self, day: str) -> dict:
        return load_metrics(self.root / "rca_data" / day / "metric", self.metric_time_source)

    def normal_window(self, system: str, day: str) -> dict:
        cdir = self.root / "construct_data" / day
        minute = sorted(os.listdir(cdir / "log"))[0][:5]
        return {"spans": load_spans([str(cdir / "trace" / f"{minute}_trace.csv")]),
                "logs": load_logs([str(cdir / "log" / f"{minute}_log.csv")], SYSTEMS[system]["logger_keys"])}

    def load_incident(self, fault: Fault, metrics: dict | None = None) -> Incident:
        ddir = self.root / "rca_data" / fault.day
        mins = _minute_files(fault.inject_time)
        spans = load_spans([str(ddir / "trace" / f"{m}_trace.csv") for m in mins])
        logs = load_logs([str(ddir / "log" / f"{m}_log.csv") for m in mins], SYSTEMS[fault.system]["logger_keys"])
        metrics = metrics if metrics is not None else self.day_metrics(fault.day)
        t0 = fault.alarm_time
        lo, hi = t0 - METRIC_WINDOW[0], t0 + METRIC_WINDOW[1]
        met = {s: d[(d.timestamp >= lo) & (d.timestamp <= hi)].reset_index(drop=True) for s, d in metrics.items()}
        return Incident(id=fault.id, alarm_time=t0, spans=spans, logs=logs, metrics=met, system=fault.system,
                        group=f"{fault.system}_{fault.day}", root_cause=fault.root, fault_type=fault.fault_type,
                        indicator=fault.indicator, extra={"day": fault.day, "inject_time": fault.inject_time})

    def prepare(self, cache_dir, systems=("TT", "OB"), workers: int = 1, log=print) -> PreparedNezha:
        """Pre-process all incidents and build reference statistics and dependency graphs.

        Writes ``incidents/<id>.pkl.gz``, ``references/<system>_<day>.pkl.gz``, ``graphs.pkl`` and ``index.csv``.
        """
        cache = Path(cache_dir)
        (cache / "incidents").mkdir(parents=True, exist_ok=True)
        (cache / "references").mkdir(parents=True, exist_ok=True)
        index, graphs, normals = [], {}, {}
        for system in systems:
            faults = self.faults(system)
            G = nx.DiGraph()
            for day in SYSTEMS[system]["days"]:
                day_faults = [f for f in faults if f.day == day]
                metrics = self.day_metrics(day)
                normal = self.normal_window(system, day)
                normals[(system, day)] = normal
                G = nx.compose(G, build_graph([normal["spans"]]))
                jobs = [(self, f, metrics) for f in day_faults]
                if workers > 1:
                    with concurrent.futures.ProcessPoolExecutor(workers) as ex:
                        incidents = list(ex.map(_load_incident_job, jobs))
                else:
                    incidents = [_load_incident_job(j) for j in jobs]
                for inc in incidents:
                    _dump(inc, cache / "incidents" / f"{inc.id}.pkl.gz")
                    G = nx.compose(G, build_graph([inc.spans]))
                    index.append({"id": inc.id, "system": system, "day": day, "alarm_time": inc.alarm_time,
                                  "root": inc.root_cause, "ftype": inc.fault_type, "indicator": inc.indicator,
                                  "n_spans": 0 if inc.spans is None else len(inc.spans),
                                  "n_logs": 0 if inc.logs is None else len(inc.logs)})
                    log(f"{inc.id}: {index[-1]['n_spans']} spans, {index[-1]['n_logs']} log lines")
                null = metric_null_distributions(metrics, [f.alarm_time for f in day_faults])
                _dump({"metric_null": null}, cache / "references" / f"{system}_{day}.metric.pkl.gz")
            graphs[system] = G
            log(f"{system}: dependency graph with {G.number_of_nodes()} services and {G.number_of_edges()} edges")
        pickle.dump(graphs, open(cache / "graphs.pkl", "wb"))
        idx = pd.DataFrame(index)
        idx.to_csv(cache / "index.csv", index=False)
        # reference corpus: fault-free window plus the pre-alarm part of every incident of the same day
        for (system, day), normal in normals.items():
            wins = []
            if normal["logs"] is not None:
                n_lg = normal["logs"]
                wins.append(window_stats(n_lg, normal["spans"], n_lg.t.min(), n_lg.t.max() + 1e-6))
            for cid in idx[(idx.system == system) & (idx.day == day)].id:
                ctx = IncidentContext(_load(cache / "incidents" / f"{cid}.pkl.gz"), graphs[system])
                if ctx.logs is not None:
                    wins.append(window_stats(ctx.logs, ctx.spans, ctx.Ts, ctx.t0))
            null = _load(cache / "references" / f"{system}_{day}.metric.pkl.gz")["metric_null"]
            ref = Reference(normal=normal, corpus=wins, metric_null=null)
            _dump(ref, cache / "references" / f"{system}_{day}.pkl.gz")
            os.remove(cache / "references" / f"{system}_{day}.metric.pkl.gz")
            log(f"{system} {day}: reference corpus with {len(wins)} windows")
        for level, name in (("service", "nezha_official_ranks.csv"), ("inner", "nezha_official_inner_ranks.csv")):
            official = self.official_ranks(idx, level)
            if official is not None:
                official.to_csv(cache / name, index=False)
        return PreparedNezha(cache)

    def official_ranks(self, index: pd.DataFrame, level: str = "service"):
        """Per-incident ranks of Nezha parsed from its official result logs (aligned with the fault lists).

        ``level`` is ``"service"`` or ``"inner"`` (inner-service level)."""
        rows = []
        for system in SYSTEMS:
            path = self.root / "log" / OFFICIAL_RESULTS[(system, level)]
            if not path.exists():
                return None
            off = parse_official_log(path)
            sub = index[index.system == system].reset_index(drop=True)
            for i, m in sub.iterrows():
                r = off.iloc[i]["rank"] if i < len(off) else np.nan
                ok = bool(i < len(off) and off.iloc[i]["ftype"] == m.ftype)
                rows.append({"id": m.id, "rank": 10 ** 6 if pd.isna(r) else int(r), "aligned": ok})
        return pd.DataFrame(rows)


def parse_official_log(path) -> pd.DataFrame:
    rows = []
    pat = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) Inject Ground Truth: (\S+), (\w+)( score (\d+))?")
    for line in open(path, errors="ignore"):
        m = pat.search(line)
        if m:
            if m.group(5) is None:
                rows.append({"time": m.group(1), "pod": m.group(2), "ftype": m.group(3), "rank": None})
            elif rows:
                rows[-1]["rank"] = int(m.group(5))
    return pd.DataFrame(rows)


def _load_incident_job(job):
    ds, fault, metrics = job
    return ds.load_incident(fault, metrics)


def _dump(obj, path):
    with gzip.open(path, "wb") as fh:
        pickle.dump(obj, fh)


def _load(path):
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


class PreparedNezha:
    """Cached incidents, references and graphs produced by :meth:`NezhaDataset.prepare`."""

    def __init__(self, cache_dir):
        self.cache = Path(cache_dir)
        self.index = pd.read_csv(self.cache / "index.csv")
        self.graphs = pickle.load(open(self.cache / "graphs.pkl", "rb"))
        self._refs = {}

    def __len__(self):
        return len(self.index)

    def ids(self, systems=("TT", "OB")) -> list:
        return [i for s in systems for i in self.index[self.index.system == s].id]

    def incident(self, cid: str) -> Incident:
        return _load(self.cache / "incidents" / f"{cid}.pkl.gz")

    def meta(self, cid: str) -> pd.Series:
        return self.index[self.index.id == cid].iloc[0]

    def reference(self, system: str, day: str) -> Reference:
        key = (system, day)
        if key not in self._refs:
            self._refs[key] = _load(self.cache / "references" / f"{system}_{day}.pkl.gz")
        return self._refs[key]

    def reference_for(self, incident: Incident) -> Reference:
        return self.reference(incident.system, incident.extra["day"])

    def graph(self, system: str) -> nx.DiGraph:
        return self.graphs[system]

    def entry(self, system: str) -> str:
        """Entry service (API gateway) of a system."""
        return SYSTEMS[system]["entry"]

    def subset(self, cid: str) -> str:
        """Evaluation subset: OB, TT-D1 (first TrainTicket day) or TT-D2."""
        m = self.meta(cid)
        if m.system == "OB":
            return "OB"
        return "TT-D1" if m.day == SYSTEMS["TT"]["days"][0] else "TT-D2"

    def official_ranks(self, level: str = "service"):
        """Official per-incident ranks of Nezha (``level``: ``"service"`` or ``"inner"``), if available."""
        path = self.cache / ("nezha_official_ranks.csv" if level == "service" else "nezha_official_inner_ranks.csv")
        return pd.read_csv(path) if path.exists() else None
