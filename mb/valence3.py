# mb/valence3.py
import argparse, glob, json, os, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cheese import pn_features, MushroomBody

CLASSES = ["pizza", "orange", "cheese"]
VALENCE = {"pizza": +1, "orange": -1, "cheese": 0}

def synth_pizza(rng, S=64):
    bg = tuple(int(x) for x in rng.integers(90, 200, 3))
    im = Image.new("RGB", (S, S), bg)
    d = ImageDraw.Draw(im)
    cx, cy, r = rng.integers(22, 42), rng.integers(22, 42), rng.integers(12, 22)
    # Brown/red disc
    col = (int(rng.integers(180, 256)), int(rng.integers(80, 160)), int(rng.integers(0, 40)))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    # Yellow cheese blobs
    for _ in range(int(rng.integers(3, 7))):
        hx, hy = np.mean([cx - r, cx + r]) + rng.normal(0, r / 4), np.mean([cy - r, cy + r]) + rng.normal(0, r / 4)
        hr = rng.uniform(1.5, 3.5)
        d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(255, 255, 0))
    # Dark red pepperoni circles
    for _ in range(int(rng.integers(4, 8))):
        hx, hy = np.mean([cx - r, cx + r]) + rng.normal(0, r / 3), np.mean([cy - r, cy + r]) + rng.normal(0, r / 3)
        hr = rng.uniform(1.0, 2.5)
        d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(150, 0, 0))
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
    arr = np.asarray(im).astype(np.float32) / 255
    arr = np.clip(arr * rng.uniform(.7, 1.2) + rng.normal(0, .03, arr.shape), 0, 1)
    return arr

def synth(kind, rng, S=64):
    if kind == "pizza":
        return synth_pizza(rng, S)
    else:
        return __import__('cheese').synth(kind, rng, S)

def load_set(rng, n_synth=200):
    X, y, src = [], [], {}
    for c in CLASSES:
        files = sorted(f for e in ("jpg", "jpeg", "png", "webp", "JPG", "JPEG", "PNG", "heic", "HEIC")
                       for f in glob.glob(os.path.join(HERE, "data", c, f"*.{e}")))
        imgs = []
        for f in files:
            try:
                if f.lower().endswith('.heic'):
                    try:
                        from pillow_heif import register_heif_opener
                        register_heif_opener()
                    except ImportError:
                        print(f"skip {f}: no HEIC support", file=sys.stderr)
                        continue
                imgs.append(np.asarray(Image.open(f).convert("RGB").resize((64, 64))).astype(np.float32) / 255)
            except Exception as e:
                print(f"skip {f}: {e}", file=sys.stderr)
        src[c] = f"{len(imgs)} real" if imgs else f"{n_synth} synthetic"
        if not imgs:
            imgs = [synth(c, rng) for _ in range(n_synth)]
        X += imgs; y += [CLASSES.index(c)] * len(imgs)
    return np.stack(X), np.array(y), src

def evaluate(F, y, shots, rng, model):
    tr = np.concatenate([rng.choice(np.where(y == c)[0], shots, replace=False) for c in range(3)])
    te = np.setdiff1d(np.arange(len(y)), tr)
    if model == "logreg":
        W = np.zeros((F.shape[1], 3)); Y = np.eye(3)[y[tr]]          # numpy softmax regression (no sklearn in env)
        for _ in range(500):
            P = np.exp(F[tr] @ W); P /= P.sum(1, keepdims=True)
            W -= 0.1 * (F[tr].T @ (P - Y) / len(tr) + 1e-3 * W)
        pred = (F[te] @ W).argmax(1)
        return float((pred == y[te]).mean())
    mb = MushroomBody(F.shape[1], rng, wiring="dense" if model == "dense" else "fly",
                      wta=(model != "nosparse"))
    for i in tr:
        mb.learn(F[i], VALENCE[CLASSES[y[i]]])
    d = mb.drive(F[te])
    median_abs_d = np.median(np.abs(d))
    threshold = 0.25 * median_abs_d
    pred = np.where(d > threshold, 0, np.where(d < -threshold, 1, 2))
    return float((pred == y[te]).mean())

def evaluate_approach_avoid(F, y, shots, rng, model):
    tr = np.concatenate([rng.choice(np.where(y == c)[0], shots, replace=False) for c in range(3)])
    te = np.setdiff1d(np.arange(len(y)), tr)
    te_mask = np.isin(y[te], [0, 1])  # pizza and orange only
    if not np.any(te_mask):
        return 0.0
    te_filtered = te[te_mask]
    y_filtered = y[te_filtered]
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=500).fit(F[tr], y[tr])
        pred = clf.predict(F[te_filtered])
        return float((pred == y_filtered).mean())
    mb = MushroomBody(F.shape[1], rng, wiring="dense" if model == "dense" else "fly",
                      wta=(model != "nosparse"))
    for i in tr:
        mb.learn(F[i], VALENCE[CLASSES[y[i]]])
    d = mb.drive(F[te_filtered])
    median_abs_d = np.median(np.abs(d))
    threshold = 0.25 * median_abs_d
    pred = np.where(d > threshold, 0, np.where(d < -threshold, 1, 2))
    pred = np.where(pred == 2, 0, pred)  # cheese -> neutral (treat as approach for this metric)
    y_binary = np.where(y_filtered == 2, 0, y_filtered)  # cheese -> approach
    return float((pred == y_binary).mean())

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
    shots_list = [1, 3, 5]
    res = {m: {s: [] for s in shots_list} for m in models}
    res_approach_avoid = {s: [] for s in shots_list}
    t0 = time.time()
    for seed in range(a.seeds):
        for m in models:
            for s in shots_list:
                res[m][s].append(evaluate(F, y, s, np.random.default_rng(1000 + seed), m))
        for s in shots_list:
            res_approach_avoid[s].append(evaluate_approach_avoid(F, y, s, np.random.default_rng(1000 + seed), "fly"))
    table = {m: {s: [float(np.mean(v)), float(np.std(v))] for s, v in d.items()} for m, d in res.items()}
    approach_avoid = {s: [float(np.mean(v)), float(np.std(v))] for s, v in res_approach_avoid.items()}
    json.dump({"sources": src, "table": table, "approach_avoid": approach_avoid},
              open(os.path.join(a.out, "valence3.json"), "w"), indent=1)
    print(f"{'model':10s}" + "".join(f"{s:>12d}-shot" for s in shots_list))
    for m in models:
        print(f"{m:10s}" + "".join(f"{table[m][s][0]:>11.2f}±{table[m][s][1]:.2f}" for s in shots_list))
    print("approach/avoid accuracy:", " ".join(f"{s}-shot: {approach_avoid[s][0]:.2f}±{approach_avoid[s][1]:.2f}" for s in shots_list))

if __name__ == "__main__":
    main()
