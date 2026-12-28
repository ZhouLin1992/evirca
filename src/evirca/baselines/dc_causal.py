"""DC-Causal-RCA: dual-channel metric representation learning with causal inference.

Service-level adaptation of the dual-channel approach of Xing, Wang and Liu (Sensors 25(11):3396, 2025):

* per-service multivariate metrics at one-minute resolution, min-max scaling fitted on fault-free minutes,
  Gaussian smoothing and sliding windows;
* a TCN channel (three residual blocks of dilated causal convolutions, dilations 1, 2, 4) and a VAE channel
  (encoder 128-64-32, latent dimension 16), fused by an MLP with a residual connection;
* three training stages: forecasting and reconstruction on normal data, NT-Xent contrastive training, and joint
  optimisation with a causal-consistency (SEM) loss and a focal detection loss on labelled anomalies;
* per-service extreme-value (GPD) calibration of the anomaly score, PC refinement of the dependency prior and
  SEM-based propagation scores that separate root causes from propagated anomalies.

Labelled anomalies come only from the training folds of an incident-level cross-fitting split.
Requires the ``neural`` extra: ``pip install "evirca[neural]"``.
"""
from __future__ import annotations

import glob
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.parametrizations import weight_norm
except ImportError as exc:  # pragma: no cover
    raise ImportError('DC-Causal-RCA requires PyTorch: pip install "evirca[neural]"') from exc

DC_METRICS = ("CpuUsage(m)", "CpuUsageRate(%)", "MemoryUsage(Mi)", "MemoryUsageRate(%)", "SyscallRead",
              "SyscallWrite", "NetworkReceiveBytes", "NetworkTransmitBytes", "PodClientLatencyP90(s)",
              "PodServerLatencyP90(s)", "PodClientLatencyP95(s)", "PodServerLatencyP95(s)", "PodClientLatencyP99(s)",
              "PodServerLatencyP99(s)", "PodWorkload(Ops)", "PodSuccessRate(%)", "NodeCpuUsageRate(%)",
              "NodeMemoryUsageRate(%)", "NodeNetworkReceiveBytes")


@dataclass
class DCCausalConfig:
    metrics: tuple = DC_METRICS
    window: int = 30                    # window length in minutes
    fault_minutes: int = 3              # duration of an injected fault
    exclude_before: int = 1             # minutes before an injection excluded from the normal data
    exclude_after: int = 8              # minutes after a fault excluded from the normal data
    post_window: float = 240.0          # seconds after the alarm whose scores characterise the incident
    smoothing: float = 1.0
    val_fraction: float = 0.15
    alpha_score: float = 0.6
    beta_kl: float = 0.1
    tau: float = 0.07
    n_views: int = 5
    loss_weights: dict = field(default_factory=lambda: {"vae": 1.0, "tcn": 0.5, "con": 0.3, "causal": 0.2,
                                                        "det": 1.0})
    epochs: dict = field(default_factory=lambda: {"pretrain": (40, 5), "contrastive": (10, 3), "joint": (8, 3)})
    batch_size: int = 64
    contrastive_windows: int = 96
    anomaly_batch: int = 16
    lr: float = 1e-3
    stride: int = 2
    evt_quantile: float = 0.95
    evt_level: float = 0.01
    causal_window: tuple = (60, 5)      # minutes before and after the alarm used for causal discovery
    pc_alpha: float = 0.05
    folds: int = 5

    @property
    def padding(self) -> int:
        return self.window + 70


def pod_to_service(pod: str) -> str:
    return pod.rsplit("-", 2)[0]


# ----------------------------------------------------------------------------------------------- data
def load_nezha_metric_day(root, system: str, day: str, cfg: DCCausalConfig) -> dict:
    """One day of Nezha pod metrics on a one-minute grid plus the day's faults."""
    files = sorted(glob.glob(os.path.join(str(root), "rca_data", day, "metric", "*_metric.csv")))
    frames = {}
    for f in files:
        df = pd.read_csv(f)
        # the textual Time column is used because the numeric TimeStamp of one pod is offset in the release
        ts = pd.to_datetime(df.Time.str.slice(0, 19), utc=True)
        df["TimeStamp"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
        frames[pod_to_service(os.path.basename(f).split("_")[0])] = df
    fl = json.load(open(os.path.join(str(root), "rca_data", day, f"{day}-fault_list.json")))
    faults = [{"id": f"{system}_{f['inject_time'].replace(' ', '_').replace(':', '')}",
               "t0": pd.Timestamp(f["inject_time"], tz="UTC").timestamp(),
               "root": pod_to_service(f["inject_pod"]), "ftype": f["inject_type"], "day": day}
              for hour in fl for f in fl[hour]]
    return metric_day(frames, faults, day, system, cfg)


def metric_day(frames: dict, faults: list, day: str, system: str, cfg: DCCausalConfig) -> dict:
    """Generic constructor: ``frames`` maps service -> DataFrame with a ``TimeStamp`` column (s) and metric columns;
    ``faults`` are dicts with ``id``, ``t0`` (alarm time, s), ``root``, ``ftype`` and ``day``."""
    metrics = list(cfg.metrics)
    t_start = min(int(df.TimeStamp.min()) for df in frames.values())
    t_end = max(int(df.TimeStamp.max()) for df in frames.values())
    T = int(round((t_end - t_start) / 60)) + 1
    svcs = sorted(frames)
    X = np.full((len(svcs), T, len(metrics)), np.nan)
    for i, s in enumerate(svcs):
        df = frames[s]
        k = np.clip(np.round((df.TimeStamp.values - t_start) / 60).astype(int), 0, T - 1)
        X[i, k, :] = df[metrics].values.astype(float)
    for i in range(len(svcs)):
        X[i] = pd.DataFrame(X[i]).ffill().bfill().fillna(0.0).values
    faults = [dict(f) for f in faults]
    for f in faults:
        f["k0"] = int(math.floor((f["t0"] - t_start) / 60)) + 1
        f["post"] = [k for k in range(T) if f["t0"] < t_start + 60 * k <= f["t0"] + cfg.post_window]
    affected = np.zeros(T, bool)
    for f in faults:
        lo, hi = f["k0"] - 1 - cfg.exclude_before, f["k0"] + cfg.fault_minutes + cfg.exclude_after
        affected[max(0, lo): min(T, hi)] = True
    return {"system": system, "day": day, "svcs": svcs, "X": X, "t_start": t_start, "T": T, "faults": faults,
            "affected": affected}


def preprocess(D: dict, cfg: DCCausalConfig) -> dict:
    """Min-max scaling fitted on fault-free minutes, Gaussian smoothing, start padding and normal windows."""
    W, pad = cfg.window, cfg.padding
    X, aff = D["X"], D["affected"]
    normal = ~aff
    lo = X[:, normal, :].min(axis=1, keepdims=True)
    hi = X[:, normal, :].max(axis=1, keepdims=True)
    Z = (X - lo) / np.maximum(hi - lo, 1e-9)
    Z = gaussian_filter1d(Z, sigma=cfg.smoothing, axis=1, mode="nearest")
    Z = np.clip(Z, -50, 50)
    Z = np.concatenate([np.repeat(Z[:, :1, :], pad, axis=1), Z], axis=1).astype(np.float32)
    affp = np.concatenate([np.ones(pad, bool), aff])          # padded minutes are never used for training
    T = Z.shape[1]
    # a window ending at minute t covers [t - W, t]: W history points for the forecast of x_t, W points for the VAE
    ok = np.array([t >= W and not affp[t - W:t + 1].any() for t in range(T)])
    ends = np.where(ok)[0]
    n_val = int(cfg.val_fraction * len(ends))
    D.update(Z=Z, off=pad, train_ends=ends[:len(ends) - n_val], val_ends=ends[len(ends) - n_val:])
    return D


# ---------------------------------------------------------------------------------------------- model
class TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, d, drop=0.2):
        super().__init__()
        self.c1 = weight_norm(nn.Conv1d(cin, cout, k, dilation=d))
        self.c2 = weight_norm(nn.Conv1d(cout, cout, k, dilation=d))
        self.pad, self.drop = (k - 1) * d, nn.Dropout(drop)
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        y = self.drop(F.relu(self.c1(F.pad(x, (self.pad, 0)))))
        y = self.drop(F.relu(self.c2(F.pad(y, (self.pad, 0)))))
        return F.relu(y + (x if self.down is None else self.down(x)))


class DualChannel(nn.Module):
    """TCN forecasting channel, VAE reconstruction channel, fusion MLP, detection head and per-service SEM."""

    def __init__(self, n_metrics: int, window: int, n_nodes: int = 1):
        super().__init__()
        m = n_metrics
        self.tcn = nn.Sequential(TCNBlock(m, 64, 3, 1), TCNBlock(64, 64, 3, 2), TCNBlock(64, 64, 3, 4))
        self.fc_head = nn.Linear(64, m)
        d = window * m
        self.enc = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32),
                                 nn.ReLU())
        self.mu, self.lv = nn.Linear(32, 16), nn.Linear(32, 16)
        self.dec = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 128),
                                 nn.ReLU(), nn.Linear(128, d))
        self.fuse_in = nn.Linear(64 + 16, 64)
        self.fuse_mlp = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))
        self.det = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.W1 = nn.Parameter(torch.randn(n_nodes, 64, 32) * 0.1)
        self.b1 = nn.Parameter(torch.zeros(n_nodes, 32))
        self.W2 = nn.Parameter(torch.randn(n_nodes, 32, 64) * 0.1)
        self.b2 = nn.Parameter(torch.zeros(n_nodes, 64))

    def forward(self, win):
        """``win``: (B, W+1, M). The TCN sees ``win[:, :-1]`` and forecasts the last point; the VAE sees
        ``win[:, 1:]``."""
        B = win.shape[0]
        h = self.tcn(win[:, :-1].transpose(1, 2))[:, :, -1]
        x_fc = self.fc_head(h)
        v = win[:, 1:].reshape(B, -1)
        e = self.enc(v)
        mu, lv = self.mu(e), self.lv(e).clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        rec = self.dec(z)
        hf = self.fuse_in(torch.cat([h, mu], 1))
        hf = hf + self.fuse_mlp(hf)
        return {"h_tcn": h, "x_fc": x_fc, "rec": rec, "mu": mu, "lv": lv, "h": hf, "v": v}


def vae_loss(o, beta_kl):
    rec = F.mse_loss(o["rec"], o["v"])
    kl = -0.5 * torch.mean(torch.sum(1 + o["lv"] - o["mu"] ** 2 - o["lv"].exp(), 1)) / o["v"].shape[1]
    return rec + beta_kl * kl


def tcn_loss(o, win):
    return F.mse_loss(o["x_fc"], win[:, -1])


def augment(win, g):
    x = win + 0.05 * torch.randn(win.shape, generator=g)                       # Gaussian noise
    x = x * (0.9 + 0.2 * torch.rand(win.shape[0], 1, 1, generator=g))          # scaling
    mask = torch.rand(win.shape[0], win.shape[1], 1, generator=g) < 0.1        # masking of 10% of the time steps
    return x.masked_fill(mask, 0.0)


def ntxent(z, sample_id, svc_id, tau):
    """Multi-positive NT-Xent: positives are other views of the same window, negatives are windows of other services."""
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / tau
    same_sample = sample_id[:, None] == sample_id[None, :]
    other_svc = svc_id[:, None] != svc_id[None, :]
    eye = torch.eye(len(z), dtype=torch.bool)
    pos = same_sample & ~eye
    sim = sim.masked_fill(~(pos | other_svc), -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


def focal(logit, y, gamma=2.0, a=0.25):
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    at = a * y + (1 - a) * (1 - y)
    return (at * (1 - pt) ** gamma * ce).mean()


def causal_loss(model, H, A, has_par):
    """SEM consistency: ``H`` (b, S, 64) embeddings, ``A`` (S, S) row-normalised parent matrix (parents = callees)."""
    Hp = torch.einsum("ij,bjd->bid", A, H)
    pred = F.relu(torch.einsum("bsd,sdh->bsh", Hp, model.W1) + model.b1)
    pred = torch.einsum("bsh,shd->bsd", pred, model.W2) + model.b2
    err = ((H - pred) ** 2).mean(-1)
    return err[:, has_par].mean() if has_par.any() else H.sum() * 0


# --------------------------------------------------------------------------------------------- training
class SystemData:
    """All days of one system; services are the union of the days' services."""

    def __init__(self, days: list, graph, cfg: DCCausalConfig):
        self.cfg = cfg
        self.days = [preprocess(D, cfg) for D in days]
        self.svcs = sorted(set().union(*[set(D["svcs"]) for D in self.days]))
        S = len(self.svcs)
        A = np.zeros((S, S), np.float32)
        for i, s in enumerate(self.svcs):
            if s in graph:
                for c in graph.successors(s):           # a caller depends on its callees
                    if c in self.svcs:
                        A[i, self.svcs.index(c)] = 1.0
        self.has_par = A.sum(1) > 0
        A[self.has_par] /= A[self.has_par].sum(1, keepdims=True)
        self.A = torch.tensor(A)
        self.has_par_t = torch.tensor(self.has_par)
        for D in self.days:
            D["sidx"] = np.array([self.svcs.index(s) for s in D["svcs"]])

    @property
    def n_metrics(self) -> int:
        return len(self.cfg.metrics)

    def new_model(self) -> DualChannel:
        return DualChannel(self.n_metrics, self.cfg.window, n_nodes=len(self.svcs))

    def windows(self, D, ends, svc_rows=None):
        W = self.cfg.window
        rows = np.arange(len(D["svcs"])) if svc_rows is None else svc_rows
        idx = np.asarray(ends)[:, None] + np.arange(-W, 1)[None, :]
        return D["Z"][rows][:, idx].reshape(-1, W + 1, self.n_metrics) if len(rows) else None

    def time_batches(self, split, rng, bt):
        items = [(di, t) for di, D in enumerate(self.days) for t in D[split + "_ends"][::self.cfg.stride]]
        order = rng.permutation(len(items)) if rng is not None else np.arange(len(items))
        for k in range(0, len(items), bt):
            yield [items[j] for j in order[k:k + bt]]

    def assemble(self, batch):
        W = self.cfg.window
        wins, gid, bidx = [], [], []
        for b, (di, t) in enumerate(batch):
            D = self.days[di]
            wins.append(D["Z"][:, t - W:t + 1, :])
            gid.append(D["sidx"])
            bidx.append(np.full(len(D["svcs"]), b))
        return torch.tensor(np.concatenate(wins)), torch.tensor(np.concatenate(gid)), np.concatenate(bidx)

    def batch_windows(self) -> int:
        return max(1, self.cfg.contrastive_windows // max(len(D["svcs"]) for D in self.days))


def embed_grid(sd, batch, out, gid, bidx):
    """Scatter per-window embeddings into a (b, S, 64) grid; services absent on a day are masked."""
    b, S = len(batch), len(sd.svcs)
    H = torch.zeros(b, S, out["h"].shape[1])
    H[torch.tensor(bidx), gid] = out["h"]
    present = torch.zeros(b, S, dtype=torch.bool)
    present[torch.tensor(bidx), gid] = True
    return H, present


def _state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def pretrain(sd: SystemData, seed: int, log=print):
    """Stage 1 (TCN and VAE on normal data) and stage 2 (contrastive training)."""
    cfg = sd.cfg
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = sd.new_model()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    tr = np.concatenate([sd.windows(D, D["train_ends"]) for D in sd.days])
    va = torch.tensor(np.concatenate([sd.windows(D, D["val_ends"]) for D in sd.days]))
    best, bad, state = 1e9, 0, None
    max_ep, patience = cfg.epochs["pretrain"]
    for ep in range(max_ep):
        model.train()
        perm = rng.permutation(len(tr))
        for k in range(0, len(perm), cfg.batch_size):
            w = torch.tensor(tr[perm[k:k + cfg.batch_size]])
            o = model(w)
            loss = vae_loss(o, cfg.beta_kl) + tcn_loss(o, w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            o = model(va)
            vl = float(vae_loss(o, cfg.beta_kl) + tcn_loss(o, va))
        log(f"  stage 1 epoch {ep}: validation loss {vl:.5f}")
        if vl < best - 1e-5:
            best, bad, state = vl, 0, _state(model)
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    bt = sd.batch_windows()
    best, bad = 1e9, 0
    max_ep, patience = cfg.epochs["contrastive"]
    for ep in range(max_ep):
        model.train()
        for batch in sd.time_batches("train", rng, bt):
            wins, gid, _ = sd.assemble(batch)
            views = torch.cat([augment(wins, g) for _ in range(cfg.n_views)])
            loss = ntxent(model(views)["h"], torch.arange(len(wins)).repeat(cfg.n_views), gid.repeat(cfg.n_views),
                          cfg.tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        vls = []
        with torch.no_grad():
            for batch in sd.time_batches("val", None, bt):
                wins, gid, _ = sd.assemble(batch)
                views = torch.cat([augment(wins, g) for _ in range(cfg.n_views)])
                vls.append(float(ntxent(model(views)["h"], torch.arange(len(wins)).repeat(cfg.n_views),
                                        gid.repeat(cfg.n_views), cfg.tau)))
        vl = float(np.mean(vls))
        log(f"  stage 2 epoch {ep}: validation loss {vl:.4f}")
        if vl < best - 1e-4:
            best, bad, state = vl, 0, _state(model)
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model


def labelled_anomalies(sd: SystemData, incidents: list):
    """Windows of the root-cause service at the post-alarm minutes of the given (training-fold) incidents."""
    out = []
    for f in incidents:
        D = next(D for D in sd.days if D["day"] == f["day"])
        if f["root"] not in D["svcs"]:
            continue
        r = D["svcs"].index(f["root"])
        out.append(sd.windows(D, [k + D["off"] for k in f["post"]], svc_rows=np.array([r])))
    if not out:
        return np.zeros((0, sd.cfg.window + 1, sd.n_metrics), np.float32)
    return np.concatenate(out)


def joint_train(sd: SystemData, base_state: dict, train_incidents: list, seed: int, log=print):
    """Stage 3: joint optimisation of all losses, starting from the pre-trained model."""
    cfg = sd.cfg
    lam = cfg.loss_weights
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    model = sd.new_model()
    model.load_state_dict(base_state)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    anom = torch.tensor(labelled_anomalies(sd, train_incidents))
    bt = sd.batch_windows()
    best, bad, state = 1e9, 0, _state(model)
    max_ep, patience = cfg.epochs["joint"]
    for ep in range(max_ep):
        model.train()
        for batch in sd.time_batches("train", rng, bt):
            wins, gid, bidx = sd.assemble(batch)
            o = model(wins)
            H, present = embed_grid(sd, batch, o, gid, bidx)
            hp = sd.has_par_t & present.all(0)
            views = torch.cat([augment(wins, g) for _ in range(cfg.n_views)])
            l_con = ntxent(model(views)["h"], torch.arange(len(wins)).repeat(cfg.n_views), gid.repeat(cfg.n_views),
                           cfg.tau)
            ai = torch.tensor(rng.integers(0, len(anom), size=min(cfg.anomaly_batch, len(anom))))
            oa = model(anom[ai])
            logits = torch.cat([model.det(o["h"]).squeeze(1), model.det(oa["h"]).squeeze(1)])
            y = torch.cat([torch.zeros(len(wins)), torch.ones(len(ai))])
            loss = (lam["vae"] * vae_loss(o, cfg.beta_kl) + lam["tcn"] * tcn_loss(o, wins) + lam["con"] * l_con
                    + lam["causal"] * causal_loss(model, H, sd.A, hp) + lam["det"] * focal(logits, y))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        vls = []
        with torch.no_grad():
            for batch in sd.time_batches("val", None, bt):
                wins, gid, bidx = sd.assemble(batch)
                o = model(wins)
                vls.append(float(lam["vae"] * vae_loss(o, cfg.beta_kl) + lam["tcn"] * tcn_loss(o, wins)))
        vl = float(np.mean(vls))
        log(f"  stage 3 epoch {ep}: validation loss {vl:.5f}")
        if vl < best - 1e-5:
            best, bad, state = vl, 0, _state(model)
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model


# ----------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def anomaly_scores(model, D: dict, ends, cfg: DCCausalConfig):
    """Anomaly score of every service of day ``D`` at the given window ends: array (S, len(ends))."""
    model.eval()
    W, M = cfg.window, len(cfg.metrics)
    S = len(D["svcs"])
    w = torch.tensor(np.stack([D["Z"][:, t - W:t + 1, :] for t in ends], 1).reshape(-1, W + 1, M))
    out = []
    for k in range(0, len(w), 2048):
        o = model(w[k:k + 2048])
        xt = w[k:k + 2048, -1]
        rec_last = o["rec"].reshape(-1, W, M)[:, -1]
        s = (cfg.alpha_score * ((xt - rec_last) ** 2).sum(1)
             + (1 - cfg.alpha_score) * ((xt - o["x_fc"]) ** 2).sum(1))
        out.append(s.numpy())
    return np.concatenate(out).reshape(S, len(ends))


def fit_evt(normal_scores, quantile: float = 0.95):
    """Per-service GPD on the upper tail; returns a map from scores to -log10 tail probabilities."""
    u = np.quantile(normal_scores, quantile)
    exc = normal_scores[normal_scores > u] - u
    try:
        c, _, sc = stats.genpareto.fit(exc, floc=0)
    except Exception:
        c, sc = 0.0, max(exc.mean(), 1e-9)
    srt = np.sort(normal_scores)
    tail_mass = 1.0 - quantile

    def tail(s):
        s = np.asarray(s, float)
        p_emp = (len(srt) - np.searchsorted(srt, s, side="left") + 1) / (len(srt) + 1)
        p_gpd = tail_mass * stats.genpareto.sf(np.maximum(s - u, 0), c, loc=0, scale=sc)
        p = np.where(s > u, p_gpd, p_emp)
        # probabilities below 1e-12 are capped; the raw score orders the capped values
        return -np.log10(np.clip(p, 1e-12, 1.0)) + 1e-3 * np.log1p(np.maximum(s, 0) / max(u, 1e-9))

    return tail


def pc_refine(data, prior_edges, names, alpha=0.05):
    """Prior (cause -> effect) edges united with the PC edges discovered on the calibrated anomaly-score series."""
    from causallearn.search.ConstraintBased.PC import pc
    edges = set(prior_edges)
    keep = np.where(data.std(0) > 1e-6)[0]
    if len(keep) < 3 or data.shape[0] < 20:
        return edges, 0
    X = (data[:, keep] - data[:, keep].mean(0)) / data[:, keep].std(0)
    X = X + 1e-6 * np.random.default_rng(0).standard_normal(X.shape)
    try:
        M = pc(X, alpha, "fisherz", show_progress=False).G.graph
    except Exception:
        return edges, 0
    n_new = 0
    for a in range(len(keep)):
        for b in range(len(keep)):
            i, j = keep[a], keep[b]
            if M[b, a] == 1 and M[a, b] == -1:                       # a -> b
                if (names[i], names[j]) not in edges:
                    n_new += 1
                edges.add((names[i], names[j]))
            elif a < b and M[a, b] == -1 and M[b, a] == -1:          # undirected: keep the prior, else both
                if (names[j], names[i]) in edges or (names[i], names[j]) in edges:
                    continue
                edges.add((names[i], names[j]))
                edges.add((names[j], names[i]))
                n_new += 2
    return edges, n_new


def sem_effects(data, edges, names):
    """SEM ``h_i = f_i(h_pa(i)) + e_i`` with MLPs; effect ``w_ij = mean |f_i(x) - f_i(x | do(x_j = E[x_j]))|``."""
    from sklearn.neural_network import MLPRegressor
    idx = {s: k for k, s in enumerate(names)}
    parents = {s: [] for s in names}
    for a, b in sorted(edges):
        if a in idx and b in idx and a != b:
            parents[b].append(a)
    Xs = (data - data.mean(0)) / np.maximum(data.std(0), 1e-6)
    w = {}
    for s, ps in parents.items():
        if not ps or Xs[:, idx[s]].std() < 1e-6:
            continue
        P, y = Xs[:, [idx[p] for p in ps]], Xs[:, idx[s]]
        f = MLPRegressor(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=2000, random_state=0).fit(P, y)
        base = f.predict(P)
        for k, p in enumerate(ps):
            Q = P.copy()
            Q[:, k] = P[:, k].mean()
            w[(p, s)] = float(np.mean(np.abs(base - f.predict(Q))))
    return parents, w


def rank_incident(model, sd: SystemData, f: dict, evt: dict, prior_edges):
    cfg = sd.cfg
    D = next(D for D in sd.days if D["day"] == f["day"])
    off = D["off"]
    k_lo = max(off, off + f["k0"] - cfg.causal_window[0])
    k_hi = min(D["Z"].shape[1] - 1, off + f["k0"] + cfg.causal_window[1])
    ends = list(range(k_lo, k_hi + 1))
    raw = anomaly_scores(model, D, ends, cfg)
    a = np.stack([evt[(D["day"], s)](raw[i]) for i, s in enumerate(D["svcs"])], 1)     # (time, S) -log10 p
    post = [k + off for k in f["post"] if k_lo <= k + off <= k_hi]
    A = {s: float(a[[ends.index(k) for k in post], i].max()) for i, s in enumerate(D["svcs"])}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        edges, n_new = pc_refine(a, prior_edges, D["svcs"], cfg.pc_alpha)
        parents, w = sem_effects(a, edges, D["svcs"])
    theta = -math.log10(cfg.evt_level)
    s_prop, comb, root_set = {}, {}, set()
    for s in D["svcs"]:
        ps = parents[s]
        ws = np.array([w.get((p, s), 0.0) for p in ps])
        if len(ps) and ws.sum() > 0:
            s_prop[s] = float(np.sum([A[p] * wi for p, wi in zip(ps, ws)]) / ws.sum())
        elif len(ps):
            s_prop[s] = float(np.mean([A[p] for p in ps]))
        else:
            s_prop[s] = 0.0
        comb[s] = A[s] - s_prop[s]
        if A[s] > theta and s_prop[s] < theta:
            root_set.add(s)
    ranking = sorted(D["svcs"], key=lambda s: (s in root_set, comb[s]), reverse=True)
    return ranking, {"A": A, "s_prop": s_prop, "root_set": sorted(root_set), "n_pc_edges": n_new}


class DCCausalRCA:
    """Cross-fitted training and evaluation of DC-Causal-RCA on the incidents of one system."""

    def __init__(self, config: DCCausalConfig | None = None, log=print):
        self.cfg = config or DCCausalConfig()
        self.log = log

    def run(self, days: list, graph, seeds=(42,), folds: int | None = None) -> pd.DataFrame:
        """``days``: outputs of :func:`metric_day`; ``graph``: caller -> callee dependency graph."""
        folds = folds or self.cfg.folds
        sd = SystemData(days, graph, self.cfg)
        system = days[0]["system"]
        incidents = [f for D in sd.days for f in D["faults"]]
        perm = np.random.default_rng(0).permutation(len(incidents))
        fold_of = {incidents[j]["id"]: k % folds for k, j in enumerate(perm)}
        prior = {(v, u) for u, v in graph.edges()}                  # callee -> caller (cause -> effect)
        rows = []
        for seed in seeds:
            t0 = time.time()
            base_state = _state(pretrain(sd, seed, self.log))
            self.log(f"{system} seed {seed}: stages 1-2 finished in {time.time() - t0:.0f} s")
            for k in range(folds):
                t1 = time.time()
                train_inc = [f for f in incidents if fold_of[f["id"]] != k]
                test_inc = [f for f in incidents if fold_of[f["id"]] == k]
                model = joint_train(sd, base_state, train_inc, seed, self.log)
                evt = {}
                for D in sd.days:
                    sc = anomaly_scores(model, D, list(np.concatenate([D["train_ends"], D["val_ends"]])), self.cfg)
                    for i, s in enumerate(D["svcs"]):
                        evt[(D["day"], s)] = fit_evt(sc[i], self.cfg.evt_quantile)
                for f in test_inc:
                    t2 = time.time()
                    ranking, info = rank_incident(model, sd, f, evt, prior)
                    rows.append({"id": f["id"], "system": system, "day": f["day"], "ftype": f["ftype"],
                                 "root": f["root"], "seed": seed, "fold": k,
                                 "rank": ranking.index(f["root"]) + 1 if f["root"] in ranking else 10 ** 6,
                                 "top": ranking[0], "n_root_set": len(info["root_set"]),
                                 "root_in_set": f["root"] in info["root_set"],
                                 "A_root": info["A"].get(f["root"], np.nan), "n_pc_edges": info["n_pc_edges"],
                                 "seconds": time.time() - t2})
                self.log(f"{system} seed {seed} fold {k}: {len(test_inc)} incidents in {time.time() - t1:.0f} s")
        return pd.DataFrame(rows)


def run_nezha(root, system: str, graph, seeds=(42,), config: DCCausalConfig | None = None, log=print,
              days=None) -> pd.DataFrame:
    """Train and evaluate DC-Causal-RCA on one Nezha system (``"OB"`` or ``"TT"``)."""
    from ..datasets.nezha import SYSTEMS
    cfg = config or DCCausalConfig()
    days = [load_nezha_metric_day(root, system, d, cfg) for d in (days or SYSTEMS[system]["days"])]
    return DCCausalRCA(cfg, log).run(days, graph, seeds)
