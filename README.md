"""
Ret-TS style traffic forecasting for Elastic Optical Networks (EONs)
====================================================================
Independent re-implementation of the ideas in:
  F. Khosravi and M. Shadaram, "Retentive Time Series: A Scalable Machine Learning
  Model for Traffic Prediction in Elastic Optical Networks," IEEE Access, vol. 13, 2025.
  DOI: 10.1109/ACCESS.2025.3585076

Pipeline
  1. traffic   : synthetic demands on NSFNET, or your own CSV
  2. model     : Ret-TS (parallel, recurrent and chunkwise modes) + GRU baseline
  3. evaluate  : MSE / MAE / MAPE against naive forecasts
  4. EON step  : turn forecasts into spectrum reservations (KSP + modulation + first-fit)

Usage
  python ret_ts_eon.py --test                 # check the three modes agree
  python ret_ts_eon.py                        # synthetic data, full pipeline
  python ret_ts_eon.py --csv traffic.csv      # rows = time, columns = demands (Gbps)
For the EON step on a CSV, name the columns "src-dst" with node ids 0-13, e.g. "0-5".

Requires: torch numpy pandas networkx matplotlib
"""
import argparse
import math
import random
import time
from dataclasses import dataclass
from itertools import combinations, islice

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# 1. Network and traffic
# --------------------------------------------------------------------------
# NSFNET, 14 nodes / 22 links, (node, node, km). Replace with your own topology.
NSFNET = [
    (0, 1, 1050), (0, 2, 1500), (0, 7, 2400), (1, 2, 600), (1, 3, 750), (2, 5, 1800),
    (3, 4, 600), (3, 10, 1950), (4, 5, 1200), (4, 6, 600), (5, 9, 1050), (5, 13, 1800),
    (6, 7, 750), (6, 9, 1350), (7, 8, 750), (8, 9, 750), (8, 11, 300), (8, 12, 300),
    (10, 11, 600), (10, 12, 750), (11, 13, 300), (12, 13, 150),
]


def synthetic_traffic(n_pairs, days, mean_gbps, seed):
    """Hourly traffic with daily + weekly cycles, growth, correlated noise and bursts."""
    rng = np.random.default_rng(seed)
    pairs = list(combinations(range(14), 2))
    pairs = [pairs[i] for i in rng.permutation(len(pairs))[:n_pairs]]
    T = days * 24
    t = np.arange(T)
    weekend = ((t // 24) % 7 >= 5).astype(float)
    out = {}
    for s, d in pairs:
        base = mean_gbps * rng.uniform(0.4, 1.6)
        phase = rng.uniform(0, 6)
        daily = 0.35 * np.sin(2 * np.pi * (t - 8 - phase) / 24)
        half = 0.12 * np.sin(4 * np.pi * (t - phase) / 24)
        growth = rng.uniform(0.0, 0.25) * t / T
        noise = np.zeros(T)                         # AR(1) noise
        eps = rng.normal(0, 0.035, T)
        for i in range(1, T):
            noise[i] = 0.85 * noise[i - 1] + eps[i]
        burst = np.zeros(T)
        for start in rng.integers(0, T, days // 6):
            length = rng.integers(2, 7)
            burst[start:start + length] += rng.uniform(0.2, 0.5)
        shape = 1 + (daily + half) * (1 - 0.4 * weekend) - 0.2 * weekend
        out[f"{s}-{d}"] = np.maximum(base * (shape + growth + noise + burst), 1.0)
    return pd.DataFrame(out)


class Windows(torch.utils.data.Dataset):
    """Sliding windows: (lookback, channels) -> (horizon, channels)."""

    def __init__(self, x, lookback, horizon):
        self.x, self.L, self.H = torch.as_tensor(x, dtype=torch.float32), lookback, horizon
        if len(self) <= 0:
            raise ValueError("A data split is too short for lookback + horizon.")

    def __len__(self):
        return len(self.x) - self.L - self.H + 1

    def __getitem__(self, i):
        return self.x[i:i + self.L], self.x[i + self.L:i + self.L + self.H]


# --------------------------------------------------------------------------
# 2. Ret-TS model
# --------------------------------------------------------------------------
@dataclass
class RetTSConfig:
    lookback: int = 168      # input length (one week of hourly samples)
    horizon: int = 24        # forecast length
    patch_len: int = 12
    stride: int = 6
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ffn_mult: int = 2
    dropout: float = 0.1
    chunk: int = 0           # 0 = parallel; >0 = hybrid (chunkwise) with this chunk size


def rotate(x, pos):
    """Rotary position encoding. x: (B, h, T, d_head), pos: (T,)."""
    half = x.size(-1) // 2
    freq = 10000 ** (-torch.arange(half, device=x.device, dtype=x.dtype) / half)
    ang = pos.to(x.dtype)[:, None] * freq
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1)


class TimeMix(nn.Module):
    """Trainable blend of each token with the previous one (needs a 1-token memory)."""

    def __init__(self, d):
        super().__init__()
        self.mu = nn.Parameter(torch.linspace(1.0, 3.0, d))   # sigmoid -> 0.73..0.95

    def forward(self, x, prev):
        shifted = torch.cat([prev, x[:, :-1]], 1)
        m = torch.sigmoid(self.mu)
        return m * x + (1 - m) * shifted


class MultiHeadRetention(nn.Module):
    """
    Each head h has its own decay gamma_h.
      parallel : Y = (Q K^T * D) V,           D[n, m] = gamma^(n-m) for n >= m, else 0
      recurrent: S_n = gamma S_{n-1} + K_n^T V_n,   Y_n = Q_n S_n
      chunkwise: parallel inside a chunk, recurrent state S between chunks
    One function covers all three: whole sequence = parallel, 1 token = recurrent.
    """

    def __init__(self, d, heads):
        super().__init__()
        if d % heads or (d // heads) % 2:
            raise ValueError("d_model / n_heads must be an even integer.")
        self.h, self.dh = heads, d // heads
        self.mix_q, self.mix_k, self.mix_v = TimeMix(d), TimeMix(d), TimeMix(d)
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.gate, self.out = nn.Linear(d, d), nn.Linear(d, d)
        self.norm = nn.LayerNorm(self.dh)                     # per head, per token
        # Fast heads (short memory) to slow heads (long memory), counted in patches.
        self.register_buffer("gamma", 1 - 2.0 ** (-2 - torch.arange(heads).float()))

    def split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dh).transpose(1, 2)

    def forward(self, x, state, offset):
        S, prev = state
        B, T, d = x.shape
        pos = torch.arange(offset, offset + T, device=x.device)
        q = rotate(self.split(self.q(self.mix_q(x, prev))), pos)
        k = rotate(self.split(self.k(self.mix_k(x, prev))), pos) / math.sqrt(self.dh)
        v = self.split(self.v(self.mix_v(x, prev)))

        i = torch.arange(T, device=x.device)
        g = self.gamma.to(x.dtype)[:, None]
        dist = (i[:, None] - i[None, :])
        D = torch.tril(g[..., None] ** dist.clamp(min=0))                  # (h, T, T)
        y = (q @ k.transpose(-1, -2) * D) @ v                             # inside chunk
        y = y + (q @ S) * (g ** (i + 1))[..., None]                       # from the past
        S = k.transpose(-1, -2) @ (v * (g ** (T - 1 - i))[..., None]) \
            + S * (g ** T)[..., None]

        y = self.norm(y).transpose(1, 2).reshape(B, T, d)
        y = self.out(F.silu(self.gate(x)) * y)                            # SiLU gate
        return y, (S, x[:, -1:])

    def init_state(self, x):
        B, d = x.size(0), x.size(-1)
        return x.new_zeros(B, self.h, self.dh, self.dh), x.new_zeros(B, 1, d)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.ret = MultiHeadRetention(c.d_model, c.n_heads)
        self.ffn = nn.Sequential(
            nn.Linear(c.d_model, c.ffn_mult * c.d_model), nn.GELU(), nn.Dropout(c.dropout),
            nn.Linear(c.ffn_mult * c.d_model, c.d_model))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, state, offset):
        y, state = self.ret(self.n1(x), state, offset)
        x = x + self.drop(y)
        return x + self.drop(self.ffn(self.n2(x))), state


class RetTS(nn.Module):
    """Channel-independent: every demand is forecast by the same shared weights."""

    def __init__(self, c: RetTSConfig):
        super().__init__()
        self.c = c
        # pad the end by one stride so the newest samples appear in two patches
        self.n_patch = (c.lookback + c.stride - c.patch_len) // c.stride + 1
        self.embed = nn.Linear(c.patch_len, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = nn.LayerNorm(c.d_model)
        self.head = nn.Sequential(nn.Flatten(1), nn.Dropout(c.dropout),
                                  nn.Linear(self.n_patch * c.d_model, c.horizon))

    def encode(self, z, chunk):
        states = [b.ret.init_state(z) for b in self.blocks]
        outs = []
        for off in range(0, z.size(1), chunk):
            h = z[:, off:off + chunk]
            for j, b in enumerate(self.blocks):
                h, states[j] = b(h, states[j], off)
            outs.append(h)
        return self.norm(torch.cat(outs, 1))

    def forward(self, x, chunk=None):
        """x: (B, lookback, C) -> (B, horizon, C). chunk: 0 parallel, 1 recurrent, n hybrid."""
        chunk = self.c.chunk if chunk is None else chunk
        B, L, C = x.shape
        mean = x.mean(1, keepdim=True)                         # instance normalization
        std = x.std(1, keepdim=True, unbiased=False) + 1e-5
        z = ((x - mean) / std).transpose(1, 2).reshape(B * C, L)
        z = F.pad(z[:, None], (0, self.c.stride), mode="replicate")[:, 0]
        z = self.embed(z.unfold(-1, self.c.patch_len, self.c.stride))
        z = self.encode(z, chunk or z.size(1))
        y = self.head(z).view(B, C, -1).transpose(1, 2)
        return y * std + mean


class GRUForecaster(nn.Module):
    """Baseline with the same normalization and channel independence."""

    def __init__(self, c, hidden=64):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, c.horizon)

    def forward(self, x):
        B, L, C = x.shape
        mean = x.mean(1, keepdim=True)
        std = x.std(1, keepdim=True, unbiased=False) + 1e-5
        z = ((x - mean) / std).transpose(1, 2).reshape(B * C, L, 1)
        _, h = self.gru(z)
        return self.head(h[-1]).view(B, C, -1).transpose(1, 2) * std + mean


# --------------------------------------------------------------------------
# 3. Training and evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(model, data, device, batch=64):
    model.eval()
    p, y = [], []
    for a, b in torch.utils.data.DataLoader(data, batch):
        p.append(model(a.to(device)).cpu())
        y.append(b)
    return torch.cat(p).numpy(), torch.cat(y).numpy()


def train(model, name, tr, va, args, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loader = torch.utils.data.DataLoader(tr, args.batch, shuffle=True)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, args.epochs + 1):
        t0, total = time.time(), 0.0
        model.train()
        for a, b in loader:
            a, b = a.to(device), b.to(device)
            loss = F.mse_loss(model(a), b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(a)
        sched.step()
        p, y = predict(model, va, device)
        val = float(((p - y) ** 2).mean())
        print(f"[{name}] epoch {ep:2d}  train {total / len(tr):.4f}  val {val:.4f}  "
              f"{time.time() - t0:.1f}s", flush=True)
        if val < best:
            best, bad = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model


def metrics(p, y, mean, std):
    """MSE/MAE on standardized data; MAE and MAPE in Gbps."""
    pg, yg = p * std + mean, y * std + mean
    return {"MSE": ((p - y) ** 2).mean(), "MAE": np.abs(p - y).mean(),
            "MAE_Gbps": np.abs(pg - yg).mean(),
            "MAPE_%": 100 * (np.abs(pg - yg) / np.maximum(np.abs(yg), 1.0)).mean()}


# --------------------------------------------------------------------------
# 4. EON resource allocation driven by the forecast
# --------------------------------------------------------------------------
# (maximum reach in km, Gbps carried by one 12.5 GHz slot). Common textbook values.
MODULATION = [(625, 50.0), (1250, 37.5), (2500, 25.0), (5000, 12.5)]   # 16QAM..BPSK


class EON:
    def __init__(self, links, slots=320, k=3, guard=1):
        self.g = nx.Graph()
        for i, (a, b, km) in enumerate(links):
            self.g.add_edge(a, b, km=km, id=i)
        self.n_links, self.slots, self.k, self.guard = len(links), slots, k, guard
        self.cache = {}

    def paths(self, s, d):
        """k shortest paths as (link ids, Gbps per slot), using the best modulation in reach."""
        if (s, d) not in self.cache:
            res = []
            for p in islice(nx.shortest_simple_paths(self.g, s, d, "km"), self.k):
                e = [self.g[a][b] for a, b in zip(p, p[1:])]
                km = sum(x["km"] for x in e)
                rate = next((r for reach, r in MODULATION if km <= reach), None)
                if rate:
                    res.append(([x["id"] for x in e], rate))
            self.cache[s, d] = res
        return self.cache[s, d]

    def allocate(self, demands):
        """Largest first, first-fit. demands: {(s, d): Gbps} -> (capacity, slot-links used)."""
        used = np.zeros((self.n_links, self.slots), bool)
        cap = {}
        for (s, d), gbps in sorted(demands.items(), key=lambda kv: -kv[1]):
            cap[s, d] = 0.0
            for ids, rate in self.paths(s, d):
                n = max(1, math.ceil(gbps / rate))
                need = n + self.guard
                if need > self.slots:
                    continue
                # same free contiguous block on every link (continuity + contiguity)
                busy = np.r_[0, np.cumsum(used[ids].any(0))]
                fits = np.flatnonzero(busy[need:] == busy[:-need])
                if len(fits):
                    used[ids, fits[0]:fits[0] + need] = True
                    cap[s, d] = n * rate
                    break
        return cap, int(used.sum())


def eon_eval(net, pairs, plan, actual, margin):
    """plan, actual: (hours, pairs) in Gbps. Reserve plan*(1+margin), then serve actual."""
    lost = blocked = used = 0.0
    for f, a in zip(plan, actual):
        cap, n = net.allocate({p: max(v, 0) * (1 + margin) for p, v in zip(pairs, f)})
        c = np.array([cap[p] for p in pairs])
        lost += np.maximum(a - c, 0).sum()
        blocked += (c == 0).sum()
        used += n
    return {"unserved_%": 100 * lost / actual.sum(),
            "blocked_%": 100 * blocked / actual.size,
            "spectrum_used_%": 100 * used / (len(plan) * net.n_links * net.slots)}


# --------------------------------------------------------------------------
# Checks and main
# --------------------------------------------------------------------------
def self_test():
    torch.manual_seed(0)
    c = RetTSConfig(dropout=0.0)
    m = RetTS(c).double().eval()
    x = torch.randn(3, c.lookback, 5, dtype=torch.double).cumsum(1)
    ref = m(x, chunk=0)
    for name, ch in [("recurrent", 1), ("hybrid-4", 4), ("hybrid-7", 7)]:
        err = (m(x, chunk=ch) - ref).abs().max().item()
        print(f"parallel vs {name:10s} max difference = {err:.2e}")
        assert err < 1e-8
    z = torch.randn(2, 20, c.d_model, dtype=torch.double)      # causality
    z2 = z.clone()
    z2[:, 12:] += 5
    d = (m.encode(z, 20) - m.encode(z2, 20)).abs().amax((0, 2))
    assert d[:12].max() < 1e-12 and d[12:].min() > 0
    print("causality OK")
    net = EON([(0, 1, 500), (1, 2, 500)], slots=10, k=1)       # 0-2 is 1000 km -> 8QAM
    cap, used = net.allocate({(0, 2): 100.0, (0, 1): 60.0, (1, 2): 500.0})
    # 500G needs 10+1 slots (blocked); 100G -> 3+1 slots x 2 links; 60G -> 2+1 slots
    assert cap == {(1, 2): 0.0, (0, 2): 112.5, (0, 1): 100.0} and used == 11
    print("spectrum allocation OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--days", type=int, default=150)
    ap.add_argument("--mean-gbps", type=float, default=400)
    ap.add_argument("--lookback", type=int, default=168)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--season", type=int, default=24, help="samples per day")
    ap.add_argument("--chunk", type=int, default=0, help="0 = parallel, n = hybrid")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--slots", type=int, default=320)
    ap.add_argument("--margin", type=float, default=0.10, help="safety margin on forecasts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.test:
        return self_test()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- data: chronological 70/10/20 split, scaled with training statistics only
    if args.csv:
        df = pd.read_csv(args.csv).select_dtypes("number").interpolate().bfill()
    else:
        df = synthetic_traffic(args.pairs, args.days, args.mean_gbps, args.seed)
    raw = df.to_numpy(np.float32)
    n1, n2 = int(0.7 * len(raw)), int(0.8 * len(raw))
    mean, std = raw[:n1].mean(0), raw[:n1].std(0) + 1e-6
    x = (raw - mean) / std
    L, H = args.lookback, args.horizon
    tr, va, te = (Windows(s, L, H) for s in (x[:n1], x[n1 - L:n2], x[n2 - L:]))
    print(f"{len(raw)} steps x {raw.shape[1]} demands on {device}; "
          f"windows {len(tr)}/{len(va)}/{len(te)}")

    # ---- models
    cfg = RetTSConfig(lookback=L, horizon=H, chunk=args.chunk)
    ret = train(RetTS(cfg), "Ret-TS", tr, va, args, device)
    gru = train(GRUForecaster(cfg), "GRU", tr, va, args, device)
    preds = {}
    preds["Ret-TS"], y = predict(ret, te, device)
    preds["GRU"], _ = predict(gru, te, device)
    hist = np.stack([te[i][0].numpy() for i in range(len(te))])
    for name, s in [("Same hour yesterday", args.season), ("Same hour last week", 7 * args.season)]:
        if s <= L:
            preds[name] = hist[:, [L - s + h % s for h in range(H)]]
    res = pd.DataFrame({k: metrics(p, y, mean, std) for k, p in preds.items()}).T
    print("\nForecast accuracy on the test set\n" + res.round(4).to_string())
    res.to_csv("forecast_metrics.csv")
    torch.save({"config": vars(cfg), "model": ret.state_dict(), "mean": mean, "std": std,
                "columns": list(df.columns)}, "ret_ts.pt")

    # ---- EON: reserve spectrum from non-overlapping test forecasts
    try:
        pairs = [tuple(map(int, c.split("-"))) for c in df.columns]
        assert all(len(p) == 2 and max(p) < 14 for p in pairs)
    except (ValueError, AssertionError):
        pairs = None
        print("\nEON step skipped: columns are not named 'src-dst'.")
    if pairs:
        net = EON(NSFNET, args.slots)
        idx = np.arange(0, len(y), H)
        gbps = lambda p: (p[idx] * std + mean).reshape(-1, len(pairs))
        actual = gbps(y)
        rows = {"Static (training peak)": eon_eval(
            net, pairs, np.broadcast_to(raw[:n1].max(0), actual.shape), actual, 0.0)}
        for k, p in preds.items():
            rows[k] = eon_eval(net, pairs, gbps(p), actual, args.margin)
        rows["Perfect forecast"] = eon_eval(net, pairs, actual, actual, 0.0)
        eon = pd.DataFrame(rows).T
        print(f"\nSpectrum reservation ({args.margin:.0%} margin on forecasts)\n"
              + eon.round(2).to_string())
        eon.to_csv("eon_metrics.csv")

    # ---- plot one week of day-ahead forecasts
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = np.arange(0, len(y), H)[:max(1, 7 * args.season // H)]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for i, a in enumerate(ax[:raw.shape[1]]):
        for lab, p, col in [("Actual", y, "#444444"), ("Ret-TS", preds["Ret-TS"], "#d1495b")]:
            a.plot(p[w, :, i].reshape(-1) * std[i] + mean[i], label=lab, color=col, lw=1.6)
        a.set_ylabel("Gbps")
        a.set_title(f"Demand {df.columns[i]}", loc="left")
    ax[0].legend(ncol=2, frameon=False, loc="upper right")
    ax[-1].set_xlabel("Time step in test set")
    fig.tight_layout()
    fig.savefig("forecast.png", dpi=130)


if __name__ == "__main__":
    main()
