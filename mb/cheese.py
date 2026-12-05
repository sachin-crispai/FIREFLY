"""Cheese-lover / orange-hater: a fly mushroom-body valence circuit that learns from a few shown
examples which objects to APPROACH (cheese, reward) and which to AVOID (orange, punishment).

Circuit (fruit-fly olfactory/visual learning, Aso et al. 2014; Kenyon-cell wiring stats from the
hemibrain/FlyWire: each KC samples ~6-7 input neurons, ~5% of KCs active per stimulus):
  image -> 64 projection neurons (PN: coarse colour + edge features, like glomeruli)
        -> 2000 Kenyon cells (each wired to 7 random PNs, top-5% winner-take-all via APL inhibition)
        -> 2 output neurons MBON_approach / MBON_avoid  (start equal)
  learning: dopamine. Reward (cheese) DEPRESSES KC->MBON_avoid synapses of the active KCs;
            punishment (orange) DEPRESSES KC->MBON_approach. One exposure is enough.
  behaviour: drive = MBON_approach - MBON_avoid -> walk toward (kwkF) / back away (bkF) / sit.

Controls (same images, same shots):
  dense     - same KC count, but each KC wired to ALL PNs (no fly sparsity), same top-5%
  nosparse  - fly wiring but no APL winner-take-all (all KCs graded)
  logreg    - logistic regression on the 64 PN features (standard ML baseline)

Images: put files in mb/data/cheese/ and mb/data/orange/ (and optionally mb/data/other/).
If a folder is empty, a synthetic stand-in set is generated so the pipeline runs now.
"""
import argparse, glob, json, os, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["cheese", "orange"]
VALENCE = {"cheese": +1, "orange": -1, "other": 0}


# ---------- images ----------
def synth(kind, rng, S=64):
    bg = tuple(int(x) for x in rng.integers(90, 200, 3))
    im = Image.new("RGB", (S, S), bg)
    d = ImageDraw.Draw(im)
    cx, cy, r = rng.integers(22, 42), rng.integers(22, 42), rng.integers(12, 22)
    if kind == "orange":
        col = (int(rng.integers(225, 256)), int(rng.integers(110, 165)), int(rng.integers(0, 40)))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        for _ in range(25):  # peel dimples
            a, rr = rng.uniform(0, 6.28), rng.uniform(0, r * .8)
            x, y = cx + rr * np.cos(a), cy + rr * np.sin(a)
            d.point((x, y), fill=tuple(max(0, c - 40) for c in col))
        d.ellipse([cx - 2, cy - r - 2, cx + 2, cy - r + 2], fill=(40, 120, 30))
    elif kind == "cheese":
        col = (int(rng.integers(235, 256)), int(rng.integers(200, 235)), int(rng.integers(60, 130)))
        a = rng.uniform(0, 6.28)
        pts = [(cx + r * np.cos(a + k * 2.1), cy + r * np.sin(a + k * 2.1)) for k in range(3)]
        d.polygon(pts, fill=col)
        for _ in range(int(rng.integers(3, 7))):  # holes
            hx, hy = np.mean([p[0] for p in pts]) + rng.normal(0, r / 4), np.mean([p[1] for p in pts]) + rng.normal(0, r / 4)
            hr = rng.uniform(1.5, 3.5)
            d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=tuple(c - 50 for c in col))
    else:
        col = tuple(int(x) for x in rng.integers(0, 256, 3))
        d.rectangle([cx - r, cy - r // 2, cx + r, cy + r // 2], fill=col)
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
    arr = np.asarray(im).astype(np.float32) / 255
    arr = np.clip(arr * rng.uniform(.7, 1.2) + rng.normal(0, .03, arr.shape), 0, 1)  # lighting + sensor noise
    return arr


def load_set(rng, n_synth=300):
    X, y, src = [], [], {}
    for c in CLASSES:
        files = sorted(f for e in ("jpg", "jpeg", "png", "webp", "JPG", "JPEG", "PNG", "heic", "HEIC")
                       for f in glob.glob(os.path.join(HERE, "data", c, f"*.{e}")))
        imgs = []
        for f in files:
            try:
                imgs.append(np.asarray(Image.open(f).convert("RGB").resize((64, 64))).astype(np.float32) / 255)
            except Exception as e:
                print(f"skip {f}: {e}", file=sys.stderr)
        src[c] = f"{len(imgs)} real" if imgs else f"{n_synth} synthetic"
        if not imgs:
            imgs = [synth(c, rng) for _ in range(n_synth)]
        X += imgs; y += [CLASSES.index(c)] * len(imgs)
    return np.stack(X), np.array(y), src


# ---------- projection neurons: 64 coarse features ----------
def pn_features(X):
    n = len(X)
    small = X.reshape(n, 8, 8, 8, 8, 3).mean((2, 4))           # 8x8x3 colour map
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    hue_orange = np.clip(r - b, 0, 1) * np.clip(r - g, 0, 1)    # reddish-orange
    hue_yellow = np.clip(g - b, 0, 1) * np.clip(1 - abs(r - g) * 3, 0, 1)
    gray = X.mean(-1)
    gx = np.abs(np.diff(gray, axis=2, append=gray[:, :, -1:])).reshape(n, 8, 8, 8, 8).mean((2, 4))  # texture / holes
    f = np.concatenate([
        hue_orange.reshape(n, 4, 2, 4, 2).mean((2, 4)).reshape(n, -1),     # 16
        hue_yellow.reshape(n, 4, 2, 4, 2).mean((2, 4)).reshape(n, -1),     # 16
        gx.reshape(n, 4, 2, 4, 2).mean((2, 4)).reshape(n, -1),             # 16
        np.stack([r.mean((1, 2)), g.mean((1, 2)), b.mean((1, 2))], 1),     # 3
        np.stack([np.percentile(a.reshape(n, -1), q, 1) for a in (r, g, b) for q in (10, 50, 90)] + [
            gray.reshape(n, -1).std(1), hue_orange.max((1, 2)), hue_yellow.max((1, 2)), gx.max((1, 2))], 1),  # 13
    ], 1)
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    return f.astype(np.float32)                                  # n x 64


# ---------- mushroom body ----------
class MushroomBody:
    def __init__(self, n_pn, rng, n_kc=2000, claws=7, sparsity=.05, wiring="fly", wta=True):
        W = np.zeros((n_kc, n_pn), np.float32)
        for k in range(n_kc):
            idx = rng.choice(n_pn, claws, replace=False) if wiring == "fly" else np.arange(n_pn)
            W[k, idx] = 1.0 if wiring == "fly" else rng.normal(0, 1, n_pn)
        self.W, self.sparsity, self.wta = W, sparsity, wta
        self.w_app = np.ones(n_kc, np.float32)   # KC -> MBON_approach
        self.w_av = np.ones(n_kc, np.float32)    # KC -> MBON_avoid

    def kc(self, f):
        a = f @ self.W.T
        if not self.wta:
            return np.maximum(a, 0) / (np.maximum(a, 0).sum(1, keepdims=True) + 1e-6)
        k = max(1, int(self.sparsity * a.shape[1]))
        thr = np.partition(a, -k, axis=1)[:, -k][:, None]          # APL: only the top 5% fire
        return (a >= thr).astype(np.float32) / k

    def learn(self, f, valence, lr=1.0):
        act = self.kc(f[None])[0] > 0
        if valence > 0: self.w_av[act] *= (1 - lr)    # reward dopamine: weaken avoid output
        if valence < 0: self.w_app[act] *= (1 - lr)   # punishment dopamine: weaken approach output

    def drive(self, f):
        k = self.kc(f)
        return k @ self.w_app - k @ self.w_av       # >0 approach, <0 avoid


# ---------- experiment ----------
def evaluate(F, y, shots, rng, model):
    tr = np.concatenate([rng.choice(np.where(y == c)[0], shots, replace=False) for c in range(2)])
    te = np.setdiff1d(np.arange(len(y)), tr)
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=500).fit(F[tr], y[tr])
        pred = clf.predict(F[te])
        return float((pred == y[te]).mean())
    mb = MushroomBody(F.shape[1], rng, wiring="dense" if model == "dense" else "fly",
                      wta=(model != "nosparse"))
    for i in tr:
        mb.learn(F[i], +1 if y[i] == 0 else -1)
    d = mb.drive(F[te])
    pred = np.where(d > 0, 0, 1)
    return float((pred == y[te]).mean())


def simulate_dog(drive, steps=40):
    """1-D arena: object at x=0, dog starts at x=1 m. Positive drive walks toward it."""
    x, path = 1.0, []
    for _ in range(steps):
        cmd = "kwkF" if drive > 0.002 else ("bkF" if drive < -0.002 else "sit")
        x += {"kwkF": -0.03, "bkF": +0.03, "sit": 0}[cmd]
        x = float(np.clip(x, 0.05, 2.0)); path.append(x)
    return path, cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    X, y, src = load_set(rng)
    F = pn_features(X)
    models = ["fly", "dense", "nosparse", "logreg"]
    shots_list = [1, 3, 5, 10]
    res = {m: {s: [] for s in shots_list} for m in models}
    t0 = time.time()
    for seed in range(a.seeds):
        for m in models:
            for s in shots_list:
                res[m][s].append(evaluate(F, y, s, np.random.default_rng(1000 + seed), m))
    table = {m: {s: [float(np.mean(v)), float(np.std(v))] for s, v in d.items()} for m, d in res.items()}

    # behaviour demo: teach with 3 cheese + 3 orange, then show 5 new of each
    r2 = np.random.default_rng(7)
    mb = MushroomBody(F.shape[1], r2)
    ci, oi = np.where(y == 0)[0], np.where(y == 1)[0]
    teach = list(r2.choice(ci, 3, replace=False)) + list(r2.choice(oi, 3, replace=False))
    for i in teach: mb.learn(F[i], +1 if y[i] == 0 else -1)
    shows = [i for i in list(r2.choice(ci, 5, replace=False)) + list(r2.choice(oi, 5, replace=False)) if i not in teach]
    trials = []
    for i in shows:
        d = float(mb.drive(F[i:i + 1])[0]); path, cmd = simulate_dog(d)
        trials.append({"shown": CLASSES[y[i]], "drive": d, "cmd": cmd, "end_m": path[-1], "path": path, "idx": int(i)})

    json.dump({"sources": src, "n": int(len(y)), "table": table, "trials": trials,
               "secs": time.time() - t0}, open(os.path.join(a.out, "results.json"), "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lab = {"fly": "fly mushroom body (7 claws, top-5%)", "dense": "dense wiring (control)",
           "nosparse": "fly wiring, no APL sparsity", "logreg": "logistic regression"}
    for m in models:
        mu = [table[m][s][0] for s in shots_list]; sd = [table[m][s][1] for s in shots_list]
        ax[0].errorbar(shots_list, mu, yerr=sd, marker="o", capsize=3, label=lab[m])
    ax[0].set_xlabel("examples shown per class"); ax[0].set_ylabel("correct approach/avoid")
    ax[0].set_ylim(.4, 1.02); ax[0].set_xscale("log"); ax[0].set_xticks(shots_list, shots_list)
    ax[0].legend(fontsize=8); ax[0].set_title("Few-shot learning: cheese = approach, orange = avoid")
    for t in trials:
        ax[1].plot(t["path"], color="goldenrod" if t["shown"] == "cheese" else "darkorange",
                   ls="-" if t["shown"] == "cheese" else "--")
    ax[1].axhline(1.0, color="gray", lw=.5); ax[1].set_xlabel("step (~0.3 s)"); ax[1].set_ylabel("dog distance to object (m)")
    ax[1].set_title("Simulated dog after 3+3 examples (solid cheese, dashed orange)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "cheese_orange.png"), dpi=110)
    grid = np.concatenate([np.concatenate([X[i] for i in shows[:5]], 1), np.concatenate([X[i] for i in shows[5:10]], 1)], 0)
    Image.fromarray((grid * 255).astype(np.uint8)).resize((grid.shape[1] * 2, grid.shape[0] * 2)).save(os.path.join(a.out, "shown.png"))

    print("images:", src)
    print(f"{'model':10s}" + "".join(f"{s:>12d}-shot" for s in shots_list))
    for m in models:
        print(f"{m:10s}" + "".join(f"{table[m][s][0]:>11.2f}±{table[m][s][1]:.2f}" for s in shots_list))
    print("dog demo:", [(t["shown"], t["cmd"]) for t in trials])


if __name__ == "__main__":
    main()
