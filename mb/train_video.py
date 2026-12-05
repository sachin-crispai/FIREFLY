"""Labels for the operator's training video (docket/videos/IMG_8541.mov, 51 s, 14:30) and a held-out test.
The operator narrates: pizza = reward (approach), orange = punish (back away), cup = neutral (sit).
Labels are by second, read off the frames: pizza on a plate / in hand, a yellow 'orange', a white-and-blue paper cup."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
VIDEO = os.path.join(ROOT, "docket/videos/IMG_8541.mov")
SEC = {"pizza": [*range(0, 17), 19, 20, *range(45, 51)], "orange": [22, *range(24, 32), *range(40, 44)],
       "cup": [*range(33, 40)], "none": [23, 32]}
TEST = {"pizza": range(45, 51), "orange": range(40, 44), "cup": range(37, 40)}   # later re-shows, held out
VAL = {"pizza": 1, "orange": -1, "cup": 0}
FPS = 4


def labelled(frames):
    out = []
    for i, x in enumerate(frames):
        s = i // FPS
        for k, ss in SEC.items():
            if s in ss:
                out.append((k, s, x))
    return out


if __name__ == "__main__":
    sys.argv = sys.argv[:1]; sys.path.insert(0, HERE)
    import live
    fl = live.video_frames(live.BG_VIDEO); fr = labelled(live.video_frames(VIDEO, FPS))
    for neutral in (False, True):
        acc = {k: [] for k in VAL}
        for seed in range(5):
            B = live.Brain(seed); B.background_from(fl + [x for k, s, x in fr if k == "none"])
            rng = np.random.default_rng(seed)
            for k, v in VAL.items():
                if k == "cup" and not neutral:
                    continue
                tr = [x for kk, s, x in fr if kk == k and s not in TEST[k]]
                for _ in range(3):                                   # 3 button presses, 3 frames each
                    for j in rng.choice(len(tr), 3, replace=False):
                        B.see(live.raw_features(tr[j]))
                    B.learn(v, k)
            for k in VAL:
                d = np.array([B.see(live.raw_features(x))[0] for kk, s, x in fr if kk == k and s in TEST[k]])
                acc[k].append(((d > live.O.thr).mean(), (d < -live.O.thr).mean()))
        print("cup trained as neutral" if neutral else "cup untrained", {k: "approach %.0f%% / avoid %.0f%%" % tuple(100 * np.mean(a, 0)) for k, a in acc.items()})
