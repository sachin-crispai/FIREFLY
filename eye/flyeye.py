"""FlyEye — the fruit-fly optic lobe, wired from the connectome, as a tiny looming detector.

Wiring source: flyvis `fib25-fib19_v2.2.json` (Lappalainen et al., Nature 2024): 65 cell types of the
Drosophila optic lobe (R1-8 photoreceptors -> lamina -> medulla -> T4/T5 motion -> Tm/TmY), 605 typed,
SIGNED (excitatory/inhibitory) edges, each with a synapse count at every hexagonal column offset.

How the connectome shapes the model (rule 1 — the brain has to matter):
  * channels      = the 65 cell types; every column of the eye has one of each
  * which channel talks to which  = the 605 connectome edges (all other 3,620 pairs are hard zero)
  * spatial kernel of each edge   = its measured synapse counts per column offset (fixed, not learned)
  * sign of each edge             = its neurotransmitter sign from the connectome (fixed, not learned)
  * learned       = ONE gain per edge (605), a bias + time constant per cell type (130), and a readout
Controls built from the same code: `rewired` (same edges/counts/signs, sources shuffled) — and a
same-size 3-D CNN (`TinyCNN`) as the standard baseline.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
CONNECTOME = HERE / "data" / "fib25-fib19_v2.2.json"
CLASSES = ["none", "loom_left", "loom_center", "loom_right"]


def load_connectome(K: int = 9, rewire_seed: int | None = None):
    """Return (names, inputs, outputs, edges) with edges = list of (src_i, tar_i, sign, kernel[K,K] counts)."""
    d = json.loads(CONNECTOME.read_text())
    names = [n["name"] for n in d["nodes"]]
    idx = {n: i for i, n in enumerate(names)}
    h = K // 2
    edges = []
    for e in d["edges"]:
        k = np.zeros((K, K), np.float32)
        for (u, v), n in e["offsets"]:
            # hex axial (u, v) -> square grid (skewed lattice); drop the rare far offsets beyond the kernel
            if abs(u) <= h and abs(v) <= h:
                k[h + v, h + u] += n
        if k.sum() > 0:
            edges.append([idx[e["src"]], idx[e["tar"]], float(e["alpha"]), k])
    inputs = [idx[n] for n in d["input_units"]]
    outputs = [idx[n] for n in d["output_units"]]
    if rewire_seed is not None:
        # Control: keep every edge's target, sign, count and kernel; shuffle WHICH cell type it comes from
        # (photoreceptor edges are kept so light still enters). Same parameter count, same sparsity.
        rng = np.random.default_rng(rewire_seed)
        movable = [i for i, e in enumerate(edges) if e[0] not in inputs]
        srcs = [edges[i][0] for i in movable]
        fixed = {(e[1], e[0]) for i, e in enumerate(edges) if i not in set(movable)}
        tars = [edges[i][1] for i in movable]
        rng.shuffle(srcs)

        def clashes():
            seen, bad = set(fixed), []
            for k, pr in enumerate(zip(tars, srcs)):
                (bad.append(k) if pr in seen else seen.add(pr))
            return bad

        bad = clashes()
        for _ in range(200000):                                  # swap clashing sources until every pair is unique
            if not bad:
                break
            k = bad[int(rng.integers(len(bad)))]; j = int(rng.integers(len(srcs)))
            srcs[k], srcs[j] = srcs[j], srcs[k]
            nb = clashes()
            if len(nb) > len(bad):
                srcs[k], srcs[j] = srcs[j], srcs[k]
            else:
                bad = nb
        assert len({(edges[i][1], s) for i, s in zip(movable, srcs)} | fixed) == len(edges), "rewire left duplicates"
        for i, s in zip(movable, srcs):
            edges[i][0] = s
    return names, inputs, outputs, edges


class FlyEye(nn.Module):
    """Leaky rate network on a column grid: tau_i dx_i/dt = -x_i + b_i + sum_j s_ji g_ji (K_ji * relu(x_j)) + I_i."""

    def __init__(self, K: int = 9, substeps: int = 2, rewire_seed: int | None = None, pool=(2, 3)):
        super().__init__()
        names, inputs, outputs, edges = load_connectome(K, rewire_seed)
        N, E = len(names), len(edges)
        self.N, self.K, self.substeps, self.pool = N, K, substeps, pool
        self.names, self.inputs, self.outputs = names, inputs, outputs
        prof = torch.zeros(E, K, K)
        src = torch.tensor([e[0] for e in edges])
        tar = torch.tensor([e[1] for e in edges])
        sign = torch.tensor([e[2] for e in edges], dtype=torch.float32)
        for i, e in enumerate(edges):
            prof[i] = torch.from_numpy(e[3])
        # normalise by each target's total input synapses so every cell type starts with O(1) drive
        tot = torch.zeros(N).index_add_(0, tar, prof.sum((1, 2)))
        prof = prof / tot[tar].clamp_min(1)[:, None, None]
        self.register_buffer("prof", prof)
        self.register_buffer("src", src)
        self.register_buffer("tar", tar)
        self.register_buffer("sign", sign)
        self.register_buffer("inp", torch.tensor(inputs))
        self.register_buffer("out", torch.tensor(outputs))
        self.log_gain = nn.Parameter(torch.zeros(E))            # 605 learned edge gains
        self.bias = nn.Parameter(torch.full((N,), 0.5))          # per cell type; resting activity > 0 (graded neurons), so no cell starts silent
        self.tau_raw = nn.Parameter(torch.full((N,), -0.5))      # per cell type, leak = sigmoid
        self.in_gain = nn.Parameter(torch.ones(1))
        F_ = len(outputs) * pool[0] * pool[1]
        self.readout = nn.Linear(F_ * 2, len(CLASSES))           # early/late pooled output cell types

    def weight(self):
        w = torch.zeros(self.N, self.N, self.K, self.K, device=self.prof.device)
        g = (self.sign * torch.exp(self.log_gain) * 2.0)[:, None, None] * self.prof
        return w.index_put((self.tar, self.src), g, accumulate=True)

    def forward(self, X, return_trace: bool = False):
        """X: [B, T, H, W] luminance 0..1 -> logits [B, 4]."""
        B, T, H, W = X.shape
        Wt = self.weight()
        alpha = torch.sigmoid(self.tau_raw)[None, :, None, None]
        b = self.bias[None, :, None, None]
        x = torch.zeros(B, self.N, H, W, device=X.device)
        mask = torch.zeros(1, self.N, 1, 1, device=X.device)
        mask[0, self.inp] = 1.0
        outs = []
        for t in range(T):
            I = mask * (self.in_gain * (X[:, t, None] - 0.5))
            for _ in range(self.substeps):
                r = F.relu(x)
                rec = F.conv2d(r, Wt, padding=self.K // 2)
                x = x + alpha * (-x + b + rec + I)
            outs.append(F.relu(x[:, self.out]))
        o = torch.stack(outs, 1)                                  # [B, T, n_out, H, W]
        k = (24 // self.pool[0], 24 // self.pool[1])              # = adaptive pool to 2x3 on the 24x24 eye; static for ONNX
        early = F.avg_pool2d(o[:, T // 2 - 3: T // 2].mean(1), k).flatten(1)
        late = F.avg_pool2d(o[:, -3:].mean(1), k).flatten(1)
        logits = self.readout(torch.cat([early, late - early], 1))
        return (logits, o) if return_trace else logits


class FlyEyeStream:
    """Frame-by-frame FlyEye for live video: same weights, keeps the network state between frames."""

    def __init__(self, m: FlyEye, H: int = 24, W: int = 24, T: int = 20):
        self.m, self.T = m.eval(), T
        with torch.no_grad():
            self.Wt = m.weight()
        self.alpha = torch.sigmoid(m.tau_raw)[None, :, None, None]
        self.b = m.bias[None, :, None, None].detach()
        self.mask = torch.zeros(1, m.N, 1, 1); self.mask[0, m.inp] = 1.0
        self.x = torch.zeros(1, m.N, H, W)
        self.buf = []                                            # pooled output maps, last T frames
        self.full = None

    @torch.no_grad()
    def step(self, frame: np.ndarray):
        """frame: [H, W] luminance 0..1 -> (probs[4] or None until warm, output-activity map [H, W])."""
        m = self.m
        I = self.mask * (m.in_gain * (torch.from_numpy(frame).float()[None, None] - 0.5))
        for _ in range(m.substeps):
            self.x = self.x + self.alpha * (-self.x + self.b + F.conv2d(F.relu(self.x), self.Wt, padding=m.K // 2) + I)
        o = F.relu(self.x[:, m.out])
        self.full = o[0]
        self.buf.append(F.adaptive_avg_pool2d(o, m.pool).flatten(1))
        self.buf = self.buf[-self.T:]
        if len(self.buf) < self.T:
            return None, o[0].mean(0).numpy()
        T = self.T
        early = torch.stack(self.buf[T // 2 - 3: T // 2]).mean(0)
        late = torch.stack(self.buf[-3:]).mean(0)
        p = F.softmax(m.readout(torch.cat([early, late - early], 1)), 1)[0].numpy()
        return p, o[0].mean(0).numpy()


class TinyCNN(nn.Module):
    """Standard baseline: a small 3-D conv net over the clip, sized to roughly match FlyEye's parameters."""

    def __init__(self, c1: int = 6, c2: int = 12):
        super().__init__()
        self.c1 = nn.Conv3d(1, c1, 3, padding=1)
        self.c2 = nn.Conv3d(c1, c2, 3, padding=1, stride=(2, 2, 2))
        self.fc = nn.Linear(c2 * 2 * 3, len(CLASSES))

    def forward(self, X):
        h = F.relu(self.c1(X[:, None] - 0.5))
        h = F.relu(self.c2(F.max_pool3d(h, (1, 2, 2))))
        h = F.adaptive_avg_pool2d(h.mean(2), (2, 3)).flatten(1)   # mean over time, 2x3 spatial
        return self.fc(h)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name, m in [("flyeye", FlyEye()), ("rewired", FlyEye(rewire_seed=1)), ("cnn", TinyCNN())]:
        y = m(torch.rand(2, 20, 24, 24))
        print(f"{name:8s} params={n_params(m):6d} out={tuple(y.shape)}")
