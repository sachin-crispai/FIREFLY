"""train.py — train FlyEye / rewired control / TinyCNN on synthetic looms; write metrics to out/runs/<model>-s<seed>.json.
usage: python train.py <flyeye|rewired|cnn> <seed> [epochs]"""
import json, sys, time, pathlib
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import stimuli as S
from flyeye import FlyEye, TinyCNN, n_params

HERE = pathlib.Path(__file__).parent
OUT = HERE / "out"; (OUT / "runs").mkdir(parents=True, exist_ok=True)
import os
DEV = os.environ.get("FLY_DEV") or ("mps" if torch.backends.mps.is_available() else "cpu")


def dataset(name, n, seed):
    p = HERE / "data" / f"{name}-{n}-{seed}.npz"
    if not p.exists():
        X, y, k = S.make_batch(np.random.default_rng(seed), n)
        np.savez_compressed(p, X=X, y=y, k=np.array(k))
    d = np.load(p)
    return torch.from_numpy(d["X"]), torch.from_numpy(d["y"]), list(d["k"])


def make(model, seed):
    torch.manual_seed(seed)
    return {"flyeye": lambda: FlyEye(), "rewired": lambda: FlyEye(rewire_seed=1000 + seed), "cnn": lambda: TinyCNN()}[model]()


@torch.no_grad()
def evaluate(m, X, y, kinds, bs=250):
    m.eval(); P = []
    for i in range(0, len(X), bs):
        P.append(F.softmax(m(X[i:i + bs].to(DEV)), 1).cpu())
    P = torch.cat(P); pred = P.argmax(1)
    loom = (y > 0).numpy(); score = (1 - P[:, 0]).numpy()
    # AUC (rank-based)
    o = np.argsort(score); r = np.empty_like(o); r[o] = np.arange(len(o))
    auc = (r[loom].sum() - loom.sum() * (loom.sum() - 1) / 2) / (loom.sum() * (~loom).sum())
    det = score > 0.5
    fa = {k: float(det[[kk == k for kk in kinds]].mean()) for k in ["recede", "translate", "dim", "static", "noise"]}
    hit = float(det[loom].mean())
    dir_acc = float((pred[loom] == y[loom]).float().mean())
    return {"acc": float((pred == y).float().mean()), "auc": float(auc), "hit": hit, "fa": fa,
            "fa_all": float(det[~loom].mean()), "dir_acc": dir_acc}


def main():
    model, seed = sys.argv[1], int(sys.argv[2]); epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    ntrain = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
    Xtr, ytr, _ = dataset("train", 6000, 1)
    Xtr, ytr = Xtr[:ntrain], ytr[:ntrain]
    Xte, yte, kte = dataset("test", 2000, 99)
    torch.manual_seed(seed)
    m = make(model, seed).to(DEV)
    lr = float(os.environ["FLY_LR"]) if os.environ.get("FLY_LR") else (2e-2 if model != "cnn" else 3e-3)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    log = open(OUT / "train.log", "a"); tag = f"{model}-s{seed}" + (f"-n{ntrain}" if ntrain != 6000 else "") + os.environ.get("FLY_SUFFIX", "")
    t0 = time.time(); g = torch.Generator().manual_seed(seed); hist = []
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xtr), generator=g); tl = 0
        for i in range(0, len(Xtr), 64):
            b = perm[i:i + 64]
            loss = F.cross_entropy(m(Xtr[b].to(DEV)), ytr[b].to(DEV))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            tl += loss.item() * len(b)
        sched.step()
        if ep % max(1, epochs // 4) and ep != epochs - 1:
            continue                                             # evaluate ~4x per run (eval is the costly part at small N)
        ev = evaluate(m, Xte, yte, kte)
        hist.append({"ep": ep, "loss": tl / len(Xtr), **{k: ev[k] for k in ("acc", "auc", "fa_all")}})
        print(f"{time.strftime('%H:%M:%S')} {tag:12s} ep{ep:2d} loss {tl/len(Xtr):.3f} acc {ev['acc']:.3f} auc {ev['auc']:.3f} "
              f"hit {ev['hit']:.2f} FA {ev['fa_all']:.2f} dimFA {ev['fa']['dim']:.2f} ({time.time()-t0:.0f}s)", file=log, flush=True)
    # CPU per-clip latency (streaming 20 frames) — the "device" number before CoreML
    mc = m.to("cpu").eval(); x1 = Xte[:1]
    with torch.no_grad():
        for _ in range(3): mc(x1)
        t1 = time.perf_counter(); [mc(x1) for _ in range(20)]; lat = (time.perf_counter() - t1) / 20 * 1000
    res = {"model": model, "seed": seed, "params": n_params(m), "epochs": epochs, "ntrain": ntrain, "lr": lr, "train_s": time.time() - t0,
           "cpu_ms_per_clip": lat, "test": evaluate(mc.to(DEV), Xte, yte, kte), "hist": hist}
    json.dump(res, open(OUT / "runs" / f"{tag}.json", "w"), indent=1)
    torch.save(m.state_dict(), OUT / "runs" / f"{tag}.pt")
    print(f"{time.strftime('%H:%M:%S')} {tag} DONE acc {res['test']['acc']:.3f} auc {res['test']['auc']:.3f}", file=log, flush=True)


if __name__ == "__main__":
    main()
