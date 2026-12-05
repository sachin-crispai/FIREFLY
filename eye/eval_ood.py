"""eval_ood.py — score every trained model on out-of-distribution test sets -> out/ood.json"""
import json, pathlib, sys
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import stimuli as S
from flyeye import FlyEye, TinyCNN
from train import evaluate, DEV, OUT, HERE

SETS = {"in-dist": {}, "bright looms": {"bright": True}, "3x noise": {"noise_mult": 3.0}, "far looms (small)": {"rf_scale": 0.35}}


def testset(name, knobs, n=1500, seed=77):
    p = HERE / "data" / f"ood-{name.replace(' ', '_')}-{n}.npz"
    if not p.exists():
        S.OOD.update({"bright": False, "noise_mult": 1.0, "rf_scale": 1.0}, **knobs)
        X, y, k = S.make_batch(np.random.default_rng(seed), n)
        S.OOD.update({"bright": False, "noise_mult": 1.0, "rf_scale": 1.0})
        np.savez_compressed(p, X=X, y=y, k=np.array(k))
    d = np.load(p)
    return torch.from_numpy(d["X"]), torch.from_numpy(d["y"]), list(d["k"])


def build(tag):
    kind, rest = tag.split("-s", 1); seed = int(rest.split("-")[0])
    return {"flyeye": lambda: FlyEye(), "rewired": lambda: FlyEye(rewire_seed=1000 + seed), "cnn": lambda: TinyCNN()}[kind]()


if __name__ == "__main__":
    tags = sys.argv[1:] or sorted(p.stem for p in (OUT / "runs").glob("*.pt"))
    data = {k: testset(k, v) for k, v in SETS.items()}
    P = OUT / "ood.json"; res = json.loads(P.read_text()) if P.exists() else {}
    for t in tags:
        m = build(t); m.load_state_dict(torch.load(OUT / "runs" / f"{t}.pt", map_location="cpu")); m.to(DEV)
        res[t] = {k: evaluate(m, *v) for k, v in data.items()}
        print(t, {k: round(v["acc"], 3) for k, v in res[t].items()}, flush=True)
    P.write_text(json.dumps(res, indent=1))
