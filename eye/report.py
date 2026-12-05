"""report.py — runs/*.json + ood.json + device.json -> out/results.json, plots, artifacts.json (right pane)."""
import json, pathlib, time, collections
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = pathlib.Path(__file__).parent / "out"
NAME = {"flyeye": "FlyEye (connectome)", "rewired": "Rewired connectome (control)", "cnn": "TinyCNN (standard baseline)"}
COL = {"flyeye": "#7c5cff", "rewired": "#f59e0b", "cnn": "#3b82f6"}
runs = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*.json"))]
ood = json.loads((OUT / "ood.json").read_text()) if (OUT / "ood.json").exists() else {}
dev = {d["tag"]: d for d in json.loads((OUT / "device.json").read_text())} if (OUT / "device.json").exists() else {}
ms = lambda v: f"{np.mean(v)*100:.1f}" + (f" ± {np.std(v)*100:.1f}" if len(v) > 1 else "")
rows = []
full = [r for r in runs if r.get("ntrain", 6000) == 6000]
for m in ["flyeye", "rewired", "cnn"]:
    R = [r for r in full if r["model"] == m]
    if not R: continue
    tags = [f"{m}-s{r['seed']}" for r in R]
    row = {"model": NAME[m], "fly": m == "flyeye", "params": R[0]["params"], "epochs": R[0]["epochs"],
           "acc %": ms([r["test"]["acc"] for r in R]), "false alarm % (dim)": ms([r["test"]["fa"]["dim"] for r in R])}
    for k in ["bright looms", "far looms (small)", "3x noise"]:
        v = [ood[t][k]["acc"] for t in tags if t in ood]
        row[f"{k} acc %"] = ms(v) if v else "…"
    d = [dev[t] for t in tags if t in dev]
    row["CoreML ms"] = f"{d[0]['ort_coreml_ms']:.2f}" if d and d[0].get("ort_coreml_ms") else "…"
    row["CPU ms (1 core)"] = f"{d[0]['ort_cpu_ms']:.2f}" if d and d[0].get("ort_cpu_ms") else f"{np.mean([r['cpu_ms_per_clip'] for r in R]):.1f}*"
    rows.append(row)
cols = ["model", "params", "epochs", "acc %", "false alarm % (dim)", "bright looms acc %", "far looms (small) acc %", "3x noise acc %", "CPU ms (1 core)", "CoreML ms"]
# data-efficiency
grp = collections.defaultdict(list)                              # (model, N, lr) -> accs
for r in runs:
    grp[(r["model"], r.get("ntrain", 6000), r.get("lr"))].append(r["test"]["acc"])
eff = collections.defaultdict(dict)                              # per (model, N): best lr's runs (favours baselines)
for (m, n, lr), v in grp.items():
    if n not in eff[m] or np.mean(v) > np.mean(eff[m][n]):
        eff[m][n] = v
lrs = {f"{m} N={n} lr={lr}": ms(v) for (m, n, lr), v in sorted(grp.items(), key=str)}
art = [{"src": "stimuli.png", "cap": "Training stimuli: looms vs recede / translate / dim / static distractors"}]
if any(len(v) > 1 or k != 6000 for d in eff.values() for k, v in d.items()):
    plt.figure(figsize=(6, 4))
    for m, d in eff.items():
        N = sorted(d); plt.errorbar(N, [np.mean(d[n]) * 100 for n in N], [np.std(d[n]) * 100 for n in N], marker="o", label=NAME[m], color=COL[m], capsize=3)
    plt.xscale("log"); plt.xlabel("training clips"); plt.ylabel("test accuracy %"); plt.title("Data efficiency"); plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "efficiency.png", dpi=100); plt.close()
    art.insert(0, {"src": "efficiency.png", "cap": "Accuracy vs. number of training clips (mean ± sd over seeds)"})
if full:
    plt.figure(figsize=(6, 4))
    for r in full:
        h = r["hist"]; plt.plot([x["ep"] + 1 for x in h], [x["acc"] * 100 for x in h], marker=".", color=COL[r["model"]], label=f"{NAME[r['model']]} s{r['seed']}")
    plt.xlabel("epoch"); plt.ylabel("test accuracy %"); plt.title("Learning curves (6,000 clips)"); plt.grid(alpha=.3); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(OUT / "curves.png", dpi=100); plt.close()
    art.insert(1, {"src": "curves.png", "cap": "Test accuracy per epoch"})
if ood:
    ks = ["in-dist", "bright looms", "far looms (small)", "3x noise"]; ms_ = [m for m in ["flyeye", "rewired", "cnn"] if any(t.startswith(m + "-") for t in ood)]
    plt.figure(figsize=(7, 4)); w = 0.8 / max(1, len(ms_))
    for i, m in enumerate(ms_):
        ts = [t for t in ood if t.startswith(m + "-s") and "-n" not in t]
        plt.bar(np.arange(len(ks)) + i * w, [np.mean([ood[t][k]["acc"] for t in ts]) * 100 for k in ks], w, label=NAME[m], color=COL[m])
    plt.xticks(np.arange(len(ks)) + w * (len(ms_) - 1) / 2, ks); plt.ylabel("accuracy %"); plt.axhline(50, ls=":", c="gray")
    plt.title("Generalisation to conditions never seen in training"); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT / "ood.png", dpi=100); plt.close()
    art.insert(0, {"src": "ood.png", "cap": "Out-of-distribution: bright looms / far looms / 3x noise (trained on dark looms only)"})
effrows = {NAME[m]: {str(n): ms(v) for n, v in sorted(d.items())} for m, d in eff.items()}
json.dump({"title": "Looming detection — connectome optic lobe vs same-size baselines", "updated": time.strftime("%H:%M:%S"),
           "columns": cols, "rows": rows, "efficiency": effrows, "all_lrs": lrs,
           "note": "Test: 2,000 held-out synthetic clips (50% looms). Mean ± sd over seeds. Data-efficiency: " + json.dumps(effrows)},
          open(OUT / "results.json", "w"), indent=1)
json.dump(art, open(OUT / "artifacts.json", "w"))
(OUT / "stamp.txt").write_text(time.ctime())
print(json.dumps(rows, indent=1)); print(json.dumps(effrows, indent=1))
