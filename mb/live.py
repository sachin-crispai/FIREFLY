"""valence live — the fly mushroom body learns, from the camera, what to APPROACH and what to AVOID,
and drives the Bittle: 🍕 pizza → walk toward it · 🍊 orange → back away · 🧀 cheese / nothing → sit.

  flybrain/.venv/bin/python mb/live.py [--port 8811] [--dog /dev/cu.usbmodem…] [--move]

Open http://127.0.0.1:8811/ (browser camera; pick any camera in the dropdown, USB webcams included).
Training is the fly's own rule, one shot at a time (Aso et al. 2014): hold the object in view, press
🍕 Reward → dopamine weakens KC→MBON_avoid on the active Kenyon cells; 🍊 Punish → weakens KC→MBON_approach.
Press "Learn background" first with nothing in view, so the scene itself maps to no Kenyon-cell code.
The dog only moves when the page's "Dog moves" switch is on (or --move); otherwise it is a dry run.
Writes plan/valence.json (state for the dashboard) and results/valence-live.jsonl (every shot + action).
"""
import argparse, glob, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cheese import MushroomBody  # noqa: E402

ST, LOG, BUSY = (os.path.join(ROOT, p) for p in ("plan/valence.json", "results/valence-live.jsonl", "results/.busy"))
S = 64


def raw_features(x):
    """cheese.pn_features without the batch z-score: 64 PN rates for ONE 64x64x3 frame (0..1)."""
    small = x.reshape(8, 8, 8, 8, 3).mean((1, 3))
    r, g, b = small[..., 0], small[..., 1], small[..., 2]
    ho = np.clip(r - b, 0, 1) * np.clip(r - g, 0, 1)
    hy = np.clip(g - b, 0, 1) * np.clip(1 - abs(r - g) * 3, 0, 1)
    gray = x.mean(-1)
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:])).reshape(8, 8, 8, 8).mean((1, 3))
    q = lambda a: a.reshape(4, 2, 4, 2).mean((1, 3)).ravel()
    return np.concatenate([q(ho), q(hy), q(gx), [r.mean(), g.mean(), b.mean()],
                           [np.percentile(a, p) for a in (r, g, b) for p in (10, 50, 90)],
                           [gray.std(), ho.max(), hy.max(), gx.max()]]).astype(np.float32)


def video_frames(path, fps=4):
    """Frames of a (phone) video as 64x64 crops: centre square of the lower 3/4, skipping a selfie PiP in the top corner."""
    import subprocess, tempfile
    from PIL import Image
    out = []
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps}", os.path.join(d, "f%04d.png")], check=True)
        for f in sorted(glob.glob(os.path.join(d, "*.png"))):
            im = Image.open(f).convert("RGB"); w, h = im.size; s = min(w, int(h * .75))
            top = h - s - (h - s) // 4 if h > w else (h - s) // 2
            out.append(np.asarray(im.crop(((w - s) // 2, top, (w - s) // 2 + s, top + s)).resize((S, S))).astype(np.float32) / 255)
    return out


VALENCE = {"pizza": 1, "orange": -1, "cup": 0}


def load_video_brain(brain):
    """Floor video → background; operator's training video → pizza/orange/cup shots."""
    import train_video as tv
    bg = video_frames(BG_VIDEO) if os.path.isfile(BG_VIDEO) else []
    if os.path.isfile(FIELD_VIDEO):                    # the pen (15:17): carpet, suitcase, wall, dog — no objects at 10–20 s, 24 s
        bg += [x for i, x in enumerate(video_frames(FIELD_VIDEO, 2)) if i // 2 in (*range(10, 21), 24)]
    if not os.path.isfile(tv.VIDEO):
        return {"background": brain.background_from(bg) if bg else 0}
    fr = tv.labelled(video_frames(tv.VIDEO, tv.FPS))
    n = brain.pretrain(bg + [x for k, _, x in fr if k == "none"], fr)
    return {"background": len(brain.bg), "shots": n, "video": os.path.basename(tv.VIDEO)}


class Brain:
    def __init__(self, seed=0):
        self.lock = threading.Lock(); self.seed = seed; self.reset()

    def reset(self):
        self.mb = MushroomBody(64, np.random.default_rng(self.seed))
        self.mb.kc = self._kc                       # exact top-5% (APL): ties can't light up every KC
        self.bg, self.shots, self.recent = [], [], []
        self.mu, self.sd = None, None

    def _kc(self, f):
        a = f @ self.mb.W.T; k = max(1, int(self.mb.sparsity * a.shape[1]))
        out = np.zeros_like(a); idx = np.argpartition(-a, k - 1, axis=1)[:, :k]
        np.put_along_axis(out, idx, 1.0 / k, axis=1); return out

    def _relearn(self):
        self.mb.w_app[:] = 1; self.mb.w_av[:] = 1
        for f, v, _ in self.shots:
            self._learn(self.norm(f), v)

    def norm(self, f):
        if self.mu is None:
            return None
        return np.clip((f - self.mu) / self.sd, -2, 2)   # PN firing saturates: one hue patch can't swamp the code

    def refit(self):
        pool = np.array([b for b in self.bg] + [f for f, _, _ in self.shots])
        self.mu = np.mean(self.bg, 0) if self.bg else pool.mean(0)
        self.sd = np.maximum(pool.std(0), 0.02)

    def see(self, f):
        with self.lock:
            self.recent = (self.recent + [f])[-6:]
            z = self.norm(f)
            if z is None or np.sqrt((z ** 2).mean()) < GATE:   # nothing new in view → no odour, no drive
                return 0.0, 0.0, 0.0              # app = av = 0 → nothing in view
            k = self.mb.kc(z[None])[0]
            app, av = float(k @ self.mb.w_app), float(k @ self.mb.w_av)
            return app - av, app, av

    SAVE = os.path.join(HERE, "out", "brain.json")

    def save(self):
        """Keep what was taught across restarts (raw PN features only; the KC wiring is seeded)."""
        try:
            json.dump({"bg": [f.tolist() for f in self.bg], "shots": [[f.tolist(), v, l] for f, v, l in self.shots]},
                      open(self.SAVE + ".tmp", "w")); os.replace(self.SAVE + ".tmp", self.SAVE)
        except Exception as e:
            print("save:", e)

    def restore(self):
        d = json.load(open(self.SAVE))
        with self.lock:
            self.bg = [np.array(f, np.float32) for f in d["bg"]]
            self.shots = [(np.array(f, np.float32), v, l) for f, v, l in d["shots"]]
            self.refit(); self._relearn()
        return {"background": len(self.bg), "shots": len(self.shots), "from": "mb/out/brain.json"}

    def background(self):
        with self.lock:
            if not self.recent:
                return
            self.bg = list(self.recent); self.refit(); self._relearn()   # old shots re-learned under the new normaliser

    def background_from(self, frames):
        with self.lock:
            self.bg = [raw_features(x) for x in frames]; self.refit(); self._relearn()
            return len(self.bg)

    def pretrain(self, bg_frames, shots, per_class=12, seed=0):
        """Floor background + labelled video shots (mb/train_video.py): pizza, then orange, then cup."""
        rng = np.random.default_rng(seed)
        with self.lock:
            self.bg = [raw_features(x) for x in bg_frames]
            self.shots = []
            for k in ("pizza", "orange", "cup"):
                xs = [x for kk, _, x in shots if kk == k]
                for j in rng.choice(len(xs), min(per_class, len(xs)), replace=False):
                    self.shots.append((raw_features(xs[j]), VALENCE[k], "cheese" if k == "cup" else k))
            self.refit(); self._relearn()
            return {k: sum(1 for *_, l in self.shots if l == k) for k in ("pizza", "orange", "cheese")}

    def learn(self, valence, label):
        with self.lock:
            fs = list(self.recent[-3:])
            if not fs:
                return 0
            self.shots += [(f, valence, label) for f in fs]
            if not self.bg:
                self.refit(); self._relearn()              # normaliser moved → re-learn every shot
            else:
                for f in fs:
                    self._learn(self.norm(f), valence)
            return len(fs)

    def _learn(self, z, valence):
        if valence:
            return self.mb.learn(z, valence)
        act = self.mb.kc(z[None])[0] > 0           # neutral (🧀): pull both outputs halfway to equal
        m = (self.mb.w_app[act] + self.mb.w_av[act]) / 2
        self.mb.w_app[act] = (self.mb.w_app[act] + m) / 2; self.mb.w_av[act] = (self.mb.w_av[act] + m) / 2


def dog_xy():
    """Where is Boots in the overhead camera? Centroid of the yellow body (bright yellow on grey carpet)."""
    if not LAST.get("xiao") or time.time() - LAST.get("xiao_t", 0) > 2:
        return None
    import io
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(LAST["xiao"])).convert("RGB")).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = (r > 140) & (g > 120) & (b < 110) & (r - b > 70) & (g - b > 60)
    if m.sum() < 25:
        return None
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()]), int(m.sum())


class SimBot:
    """A virtual Boots: same commands, no hardware — for the on-screen simulation (plan/sim.html)."""
    where = "simulation"
    def stand(self): ANIM.update(kind="stand", t=time.time())
    def skill(self, name, wait=False):
        ANIM.update(kind=name, t=time.time()); time.sleep(1.2 if wait else 0); return True
    def rest(self): ANIM.update(kind="rest", t=time.time())
    def close(self): pass


ANIM = {"kind": "rest", "t": 0.0}


class DogdBot:
    """The dog through dogd (dog/dogd.py, :8812) — it owns the dog (USB now, Bluetooth later); we send keyed ops."""
    URL = "http://127.0.0.1:8812"

    def __init__(self):
        import urllib.request
        self.u = urllib.request
        self.key = open(os.path.join(ROOT, "dog/.owner-key")).read().strip()
        st = json.loads(self.u.urlopen(self.URL + "/api/state", timeout=2).read())
        if not st.get("connected"):
            raise RuntimeError(f"dogd up but dog not connected: {st.get('error')}")
        self.where = st.get("port") or "dogd"

    def op(self, **c):
        r = self.u.Request(self.URL + "/api/cmd", data=json.dumps(c).encode(), method="POST",
                           headers={"X-Dog-Key": self.key, "Content-Type": "application/json", "Host": "127.0.0.1"})
        return json.loads(self.u.urlopen(r, timeout=8).read())

    def stand(self): self.op(op="stand")
    def skill(self, name, wait=False): return self.op(op="skill", name=name).get("ok")
    def rest(self): self.op(op="rest")
    def close(self): pass


class Dog:
    """Owns the serial port while armed (results/.busy pauses dogwatch). Acts on a stable decision."""
    def __init__(self, port, walk_s, gap):
        self.port, self.walk_s, self.gap = port, walk_s, gap
        self.bot, self.armed, self.last, self.state, self.busy = None, False, 0.0, "dry run", False
        self.pos, self.pose, self.dance_ok, self.step_s = 0, "up", None, O.step_s
        self.refuse_ok, self.nudge_s, self.turn_s = None, O.nudge_s, O.turn_s
        self.home_xy, self.fwd = None, None      # camera home (pixels) + pixels per forward step (learned)
        self.lock = threading.Lock()

    def arm(self, on, sim=False):
        with self.lock:
            if on and sim:
                if self.bot: self._arm(False)
                self.bot, self.via, self.armed = SimBot(), "sim", True
                self.bot.stand(); self.state = "SIMULATION (no hardware)"; return True
            if not on and getattr(self, "via", "") == "sim":
                self.bot, self.armed, self.state = None, False, "dry run"; ANIM.update(kind="rest", t=time.time()); return False
            return self._arm(on)

    def _arm(self, on):
        if on and not self.bot:
            try:                                   # dogd running? it owns the port — go through it
                self.bot = DogdBot(); self.bot.stand(); self.state = f"armed via dogd ({self.bot.where})"; self.via = "dogd"
                self.armed = True; return True
            except Exception as e:
                if os.path.exists(os.path.join(ROOT, "dog/.owner-key")) and "Connection refused" not in str(e):
                    self.state = f"dogd: {e}"
            self.via = "serial"
            open(BUSY, "w").close(); time.sleep(0.5)
            try:
                from flybrain_edge.bittle import Bittle, open_transport
                self.bot = Bittle(open_transport(port=self.port)); self.bot.connect(); self.bot.stand()
                self.state = f"armed on {self.port}"
            except Exception as e:
                self.bot = None; os.path.exists(BUSY) and os.remove(BUSY)
                self.state = f"dog connect failed: {e}"; return False
        if not on and self.bot:
            try: self.bot.rest()
            except Exception: pass
            try: self.bot.close()
            except Exception: pass
            if getattr(self, "via", "") == "serial": os.path.exists(BUSY) and os.remove(BUSY)
            self.bot = None; self.state = "dry run"
        self.armed = bool(on and self.bot); return self.armed

    # ---- behaviour: a 1-D track, centre = 0, never more than LIMIT steps either way ----
    LIMIT, FWD, BACK = 4, 2, 3
    DANCE = ("wh", "chr", "hi")          # wag/wave head, cheers, hi — first one the firmware knows
    REFUSE = ("jmp", "hu", "ck")         # punish: jump up / hands up / look around ("no!") — first one known
    NUDGE = {"f": ("wkF", 1), "b": ("bkF", 1), "l": ("vtL", 0), "r": ("vtR", 0)}

    def act(self, kind, manual=False):
        """kind: reward (walk toward + dance) · punish (back away) · neutral (sit) · center (walk back to 0) · setcenter."""
        if kind == "setcenter":
            self.pos = 0; h = dog_xy(); self.home_xy = None if h is None else h[0]
            log({"t": time.time(), "action": kind, "home_xy": None if h is None else h[0].tolist()}); return True
        if self.busy or (not manual and time.time() - self.last < self.gap):
            return False
        if not manual and kind == "neutral" and self.pose == "sit":
            return False                      # already sitting: don't re-send
        self.last = time.time()
        log({"t": self.last, "action": kind, "manual": manual, "pos": self.pos, "moved": self.armed})
        if self.armed:
            self.busy = True
            threading.Thread(target=self._go, args=(kind,), daemon=True).start()
        return True

    def _walk(self, steps):
        if not steps:
            return
        if self.pose == "sit":
            self.bot.stand(); time.sleep(0.6)
        a = dog_xy()
        self.bot.skill("wkF" if steps > 0 else "bkF", wait=False); time.sleep(abs(steps) * self.step_s)
        self.bot.stand(); self.pos += steps; self.pose = "up"
        time.sleep(0.8); b = dog_xy()
        if a is not None and b is not None and abs(steps) >= 2:      # learn which way "forward" is on camera
            v = (b[0] - a[0]) / steps
            if np.linalg.norm(v) > 1:
                self.fwd = v if self.fwd is None else 0.6 * self.fwd + 0.4 * v

    def _home_by_camera(self):
        """Closed loop on the overhead camera: walk along the learned forward axis until Boots is back on his mat."""
        u = self.fwd / np.linalg.norm(self.fwd); px_step = np.linalg.norm(self.fwd)
        for _ in range(12):
            time.sleep(0.6); h = dog_xy()
            if h is None:
                break
            off = float(np.dot(h[0] - self.home_xy, u)) / px_step          # in steps, + = in front of home
            self.state = f"homing: {off:+.1f} steps from home"
            if abs(off) < 0.4:
                break
            t = min(abs(off), 2) * self.step_s
            self.bot.skill("bkF" if off > 0 else "wkF", wait=False); time.sleep(max(t, 0.15)); self.bot.stand()
        self.pos = 0; self.pose = "up"

    def _go(self, kind):
        try:
            if kind == "reward":
                self._walk(min(self.FWD, self.LIMIT - self.pos)); time.sleep(0.3)
                for name in ([self.dance_ok] if self.dance_ok else self.DANCE):
                    ok = self.bot.skill(name, wait=True)
                    if ok is not False:
                        self.dance_ok = name; break
                time.sleep(0.3); self.bot.stand(); self.pose = "up"
            elif kind == "punish":
                for name in ([self.refuse_ok] if self.refuse_ok else self.REFUSE):
                    ok = self.bot.skill(name, wait=True)
                    if ok is not False:
                        self.refuse_ok = name; break
                time.sleep(0.4); self.bot.stand(); self.pose = "up"; time.sleep(0.4)
                self._walk(-min(self.BACK, self.LIMIT + self.pos))
            elif kind.startswith("nudge_"):                 # ~1 inch / small turn, position count unchanged
                g, _ = self.NUDGE[kind[-1]]
                if self.pose == "sit":
                    self.bot.stand(); time.sleep(0.6)
                self.bot.skill(g, wait=False); time.sleep(self.turn_s if kind[-1] in "lr" else self.nudge_s)
                self.bot.stand(); self.pose = "up"
            elif kind == "neutral":
                self.bot.skill("sit", wait=True); self.pose = "sit"
            elif kind == "center":
                if self.home_xy is not None and self.fwd is not None and dog_xy() is not None:
                    self._home_by_camera()
                else:
                    self._walk(-self.pos)
            self.state = f"armed via {getattr(self, 'via', '?')} · {kind} done · position {self.pos:+d}"
        except Exception as e:
            self.state = f"dog error: {e}"
        finally:
            self.busy = False


def log(rec):
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def pick_dog_port():
    ps = sorted(glob.glob("/dev/cu.usbmodem*"))
    named = [p for p in ps if not p[len("/dev/cu.usbmodem"):].isdigit()]   # XIAO (Espressif JTAG) is all-digit
    return (named or ps or [None])[0]


A = argparse.ArgumentParser(); A.add_argument("--port", type=int, default=8811); A.add_argument("--dog")
A.add_argument("--move", action="store_true"); A.add_argument("--thr", type=float, default=0.10)
A.add_argument("--stable", type=int, default=4); A.add_argument("--walk-s", type=float, default=1.2)
A.add_argument("--gap", type=float, default=3.0); A.add_argument("--step-s", type=float, default=0.5, help="seconds of gait = one step (4 steps ≈ 1 foot)")
A.add_argument("--nudge-s", type=float, default=0.2, help="≈1 inch of walking"); A.add_argument("--turn-s", type=float, default=0.35)
A.add_argument("--home-frames", type=int, default=60, help="frames of empty field (~6 s) before walking back to centre"); A.add_argument("--gate", type=float, default=0.8)
A.add_argument("--bg-video", default=os.path.join(ROOT, "docket/videos/IMG_8540.MOV"),
               help="floor video the background is learned from at start (operator, 14:21: striped carpet, moving camera)")
O = A.parse_args(); GATE = O.gate; BG_VIDEO = O.bg_video
FIELD_VIDEO = os.path.join(ROOT, "docket/videos/IMG_8542.mov")
BRAIN = Brain(); DOG = Dog(O.dog or pick_dog_port(), O.walk_s, O.gap)
STATE = {"decision": "sit", "streak": 0, "drive": 0.0, "frames": 0}
LAST = {"out": None, "xiao": None, "xiao_t": 0.0}
AUTO = {"on": False}        # camera drives the dog only when switched on (buttons always work)
VH = {"h": [], "rc": 0.0}                               # battery voltage history (charge-rate trend)


TICK = threading.Lock()


def tick(rgba):
    with TICK:
        return _tick(rgba)


def _tick(rgba):
    x = np.frombuffer(rgba, np.uint8).reshape(S, S, 4)[..., :3].astype(np.float32) / 255
    d, app, av = BRAIN.see(raw_features(x))
    dec = "approach" if d > O.thr else ("avoid" if d < -O.thr else ("sit" if app + av > 0 else "none"))
    STATE["streak"] = STATE["streak"] + 1 if dec == STATE["decision"] else 1
    STATE.update(decision=dec, drive=d, frames=STATE["frames"] + 1)
    acted = None
    if AUTO["on"] and dec == "none" and DOG.armed and DOG.pos and STATE["streak"] >= O.home_frames:
        if DOG.act("center"):                          # empty field for a while → walk back to the centre
            acted = "center"
    if dec != "none" and STATE["streak"] >= O.stable and AUTO["on"]:
        kind = {"approach": "reward", "avoid": "punish", "sit": "neutral"}[dec]
        if DOG.act(kind):
            acted = kind
    out = {"drive": round(d, 3), "app": round(app, 3), "av": round(av, 3), "decision": dec, "acted": acted,
           "streak": STATE["streak"], "armed": DOG.armed, "pos": DOG.pos, "busy": DOG.busy, "step_s": DOG.step_s, "auto": AUTO["on"],
           "sim": getattr(DOG, "via", "") == "sim", "anim": ANIM["kind"], "anim_age": round(time.time() - ANIM["t"], 2),
           "home": DOG.home_xy is not None, "axis": DOG.fwd is not None, "dog": DOG.state, "dog_port": DOG.port,
           "bg": len(BRAIN.bg), "shots": {k: sum(1 for *_, l in BRAIN.shots if l == k) for k in ("pizza", "orange", "cheese")}}
    LAST["out"] = out
    if STATE["frames"] % 10 == 0:
        with open(ST + ".tmp", "w") as f:
            json.dump(dict(out, at=time.strftime("%H:%M:%S")), f)
        os.replace(ST + ".tmp", ST)
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        o = self.headers.get("Origin", "")
        if o in ("http://127.0.0.1:8809", "http://127.0.0.1:8812"):               # display plane + dog panel
            self.send_header("Access-Control-Allow-Origin", o)
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if path == "/dog":                                       # dogd summary for the display plane
            try:
                import urllib.request
                d = json.loads(urllib.request.urlopen("http://127.0.0.1:8812/api/state", timeout=2).read())
                if d.get("connected") and time.time() - (d.get("voltage_t") or 0) > 20 and not DOG.busy:
                    try:                                          # fresh battery reading every ~20 s
                        r = urllib.request.Request("http://127.0.0.1:8812/api/cmd", data=b'{"op":"voltage"}', method="POST",
                            headers={"X-Dog-Key": open(os.path.join(ROOT, "dog/.owner-key")).read().strip(), "Content-Type": "application/json"})
                        urllib.request.urlopen(r, timeout=4).read()
                        d = json.loads(urllib.request.urlopen("http://127.0.0.1:8812/api/state", timeout=2).read())
                    except Exception:
                        pass
                if "Service Discovery" in str(d.get("error")) and not DOG.armed and time.time() - VH["rc"] > 60:
                    VH["rc"] = time.time()                       # stale Bluetooth link (e.g. after charging) → reconnect
                    try:
                        r = urllib.request.Request("http://127.0.0.1:8812/api/cmd", data=b'{"op":"reconnect"}', method="POST",
                            headers={"X-Dog-Key": open(os.path.join(ROOT, "dog/.owner-key")).read().strip(), "Content-Type": "application/json"})
                        urllib.request.urlopen(r, timeout=60).read()
                    except Exception:
                        pass
                v = d.get("voltage")       # Bittle X 2S Li-ion: 8.4 V full · ~7.4 V nominal · ≤6.8 V low
                pct = None if v is None or v < 5 else int(max(0, min(100, (v - 6.8) / (8.4 - 6.8) * 100)))
                vt = d.get("voltage_t")
                if v is not None and v >= 5 and vt and (not VH["h"] or VH["h"][-1][0] != vt):
                    VH["h"] = [p for p in VH["h"] if vt - p[0] < 600] + [(vt, v)]
                rate = eta = None
                pts = [p for p in VH["h"] if p[0] > (vt or 0) - 300]
                if len(pts) >= 4 and pts[-1][0] - pts[0][0] > 60:
                    ts = np.array([p[0] for p in pts]); vs = np.array([p[1] for p in pts])
                    rate = float(np.polyfit(ts - ts[0], vs, 1)[0] * 60)          # volts per minute
                    if rate > 0.002 and v < 8.4:
                        eta = round((8.4 - v) / rate)
                return self.send(200, dict({k: d.get(k) for k in ("connected", "port", "voltage", "low_power", "mode", "error")},
                                           rate=None if rate is None else round(rate, 4), eta_min=eta, samples=len(pts),
                                           pct=pct, voltage_age=round(time.time() - (d.get("voltage_t") or 0)), off=v is not None and v < 5))
            except Exception as e:
                return self.send(200, {"connected": False, "error": f"dogd not reachable: {e}"})
        if path == "/state":
            h = dog_xy()
            return self.send(200, dict(LAST["out"] or {}, dog_seen=None if h is None else [round(float(v)) for v in h[0]], xiao_age=round(time.time() - LAST["xiao_t"], 1) if LAST["xiao"] else None))
        if path == "/xiao.jpg" and LAST["xiao"]:
            return self.send(200, LAST["xiao"], "image/jpeg")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n) if n else b""
        if u.path == "/frame" and len(body) == S * S * 4:
            return self.send(200, tick(body))
        if u.path == "/xiao":                                   # mb/xiao_cam.py: the dog's own camera
            LAST["xiao"], LAST["xiao_t"] = body, time.time(); return self.send(200, {"ok": True})
        if u.path == "/set":
            if "auto" in q: AUTO["on"] = q["auto"][0] == "1"
            if "step_s" in q: DOG.step_s = max(0.1, min(2.0, float(q["step_s"][0])))
            return self.send(200, {"step_s": DOG.step_s, "limit_steps": DOG.LIMIT, "auto": AUTO["on"]})
        if u.path == "/do":                                     # manual: Happy/Reward · Neutral · Punish · centre
            kind = q.get("kind", [""])[0]
            if kind not in ("reward", "punish", "neutral", "center", "setcenter", "nudge_f", "nudge_b", "nudge_l", "nudge_r"):
                return self.send(400, {"error": "kind?"})
            if kind != "setcenter" and not DOG.armed:
                return self.send(200, {"ok": False, "error": "arm the dog first (Dog moves: ON)", "pos": DOG.pos})
            ok = DOG.act(kind, manual=True)
            return self.send(200, {"ok": ok, "kind": kind, "pos": DOG.pos, "busy": not ok})
        if u.path == "/learn":
            lab = q.get("label", ["?"])[0]; v = {"pizza": 1, "orange": -1, "cheese": 0}.get(lab)
            if v is None:
                return self.send(400, {"error": "label must be pizza|orange|cheese"})
            k = BRAIN.learn(v, lab); BRAIN.save(); log({"t": time.time(), "learn": lab, "valence": v, "frames": k})
            return self.send(200, {"ok": bool(k), "frames": k})
        if u.path == "/background" and q.get("video"):
            k = BRAIN.background_from(video_frames(BG_VIDEO)); log({"t": time.time(), "background_video": BG_VIDEO, "frames": k})
            return self.send(200, {"ok": True, "frames": k, "video": os.path.basename(BG_VIDEO)})
        if u.path == "/background":
            BRAIN.background(); BRAIN.save(); log({"t": time.time(), "background": len(BRAIN.bg)})
            return self.send(200, {"ok": True, "frames": len(BRAIN.bg)})
        if u.path == "/reset":
            BRAIN.reset(); k = load_video_brain(BRAIN) if q.get("video") else {}; BRAIN.save()
            log({"t": time.time(), "reset": True, **k}); return self.send(200, {"ok": True, **k})
        if u.path == "/arm":
            on = q.get("on", ["0"])[0] == "1"; sim = q.get("sim", ["0"])[0] == "1"; ok = DOG.arm(on, sim)
            if sim: AUTO["on"] = on                      # simulation = camera drives the virtual dog
            return self.send(200, {"armed": ok, "dog": DOG.state})
        self.send(400, {"error": "bad request"})


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FIREFLY · Valence live</title><style>
body{margin:0;font:18px/1.35 -apple-system,system-ui,sans-serif;background:#0b0f1a;color:#e8ecf8}
h1{font-size:22px;margin:12px 16px}.row{display:flex;gap:16px;padding:0 16px;flex-wrap:wrap}
video{width:420px;max-width:100%;border-radius:10px;transform:scaleX(-1);background:#000}
.panel{flex:1;min-width:300px}.big{font-size:56px;font-weight:800;margin:6px 0}
.approach{color:#4ade80}.avoid{color:#f87171}.sit{color:#94a3b8}
button,select{font:inherit;padding:10px 14px;margin:4px;border-radius:10px;border:0;cursor:pointer;background:#1e293b;color:#e8ecf8}
.pz{background:#15803d}.or{background:#c2410c}.ch{background:#a16207}.arm.on{background:#dc2626}
.bar{height:18px;background:#1e293b;border-radius:9px;position:relative;margin:8px 0}
.bar i{position:absolute;top:0;bottom:0;left:50%;background:#38bdf8;border-radius:9px}
small{color:#94a3b8}#log{font:13px ui-monospace,monospace;color:#94a3b8;max-height:160px;overflow:auto}
@media(max-width:640px){.big{font-size:40px}video{width:100%}}</style></head><body>
<h1>🪰 FIREFLY · mushroom-body valence — 🍕 approach · 🍊 avoid · 🥤 sit</h1>
<div class="row"><div><video id="v" autoplay playsinline muted></video><br>
<select id="cam"></select><button id="go">Start camera</button><br>
<div id="xw" hidden><img id="xi" style="width:320px;image-rendering:pixelated;border-radius:10px"><br><small>🐶 dog camera (XIAO over Bluetooth) · <span id="xa"></span></small></div>
<small>1) floor background is pre-learned from the floor video (or nothing in view → <b>Learn background</b>) · 2) show 🍕 → <b>Reward</b> (2–3×, move it a bit) · 3) show 🍊 → <b>Punish</b> · 4) test, then arm the dog</small></div>
<div class="panel"><div id="dec" class="big sit">—</div>
<div class="bar"><i id="bar"></i></div><small>drive = MBON<sub>approach</sub> − MBON<sub>avoid</sub> · <span id="nums"></span></small><br>
<button id="bgb">Learn background (live)</button><button id="bgv">Background from floor video</button>
<button class="pz" data-l="pizza">🍕 Reward (approach)</button>
<button class="or" data-l="orange">🍊 Punish (avoid)</button>
<button class="ch" data-l="cheese">🥤 Neutral (sit)</button>
<button id="vid">Train from video (🍕🍊🥤)</button><button id="rst">Reset brain (blank)</button><br>
<button id="arm" class="arm">Dog moves: OFF (dry run)</button> <small id="dog"></small>
<div id="shots"></div><div id="log"></div></div></div>
<canvas id="c" width="64" height="64" hidden></canvas>
<script>
const v=document.getElementById('v'),c=document.getElementById('c'),x=c.getContext('2d',{willReadFrequently:true}),$=id=>document.getElementById(id);
let armed=false,run=false;const L=m=>{$('log').innerHTML=new Date().toLocaleTimeString()+' '+m+'<br>'+$('log').innerHTML};
async function cams(){const d=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind=='videoinput');
 $('cam').innerHTML=d.map(d=>`<option value="${d.deviceId}">${d.label||'camera'}</option>`).join('')}
$('go').onclick=async()=>{const id=$('cam').value;v.srcObject?.getTracks().forEach(t=>t.stop());
 v.srcObject=await navigator.mediaDevices.getUserMedia({video:id?{deviceId:{exact:id},width:640,height:480}:{width:640,height:480}});
 await cams();if(!run){run=true;loop()}};cams();
async function loop(){if(v.videoWidth){const s=Math.min(v.videoWidth,v.videoHeight);
 x.drawImage(v,(v.videoWidth-s)/2,(v.videoHeight-s)/2,s,s,0,0,64,64);
 try{const r=await (await fetch('/frame',{method:'POST',body:x.getImageData(0,0,64,64).data})).json();show(r)}catch(e){}}
 setTimeout(loop,100)}
async function poll(){if(!run){try{const r=await (await fetch('/state')).json();if(r.decision)show(r);
 if(r.xiao_age!=null){$('xw').hidden=false;$('xi').src='/xiao.jpg?'+Date.now();$('xa').textContent=r.xiao_age<2?'live':'stale '+r.xiao_age+' s'}}catch(e){}}
 setTimeout(poll,200)}poll();
function show(r){const e=$('dec');e.className='big '+r.decision;
 e.textContent=({approach:'🍕 APPROACH',avoid:'🍊 AVOID',sit:'🥤 SIT',none:'· floor ·'}[r.decision]||r.decision)+'  ['+(r.pos>0?'+':'')+r.pos+']';
 const w=Math.max(-1,Math.min(1,r.drive))*50;$('bar').style.left=(w<0?50+w:50)+'%';$('bar').style.width=Math.abs(w)+'%';
 $('nums').textContent=`${r.drive.toFixed(2)} (app ${r.app.toFixed(2)} / av ${r.av.toFixed(2)}) · bg ${r.bg} frames`;
 $('shots').innerHTML=`<small>shots: 🍕 ${r.shots.pizza} · 🍊 ${r.shots.orange} · dog ${r.dog_port||'none'} — ${r.dog}</small>`;
 if(r.acted)L((r.armed?'DOG ':'(dry) ')+r.acted)}
document.querySelectorAll('[data-l]').forEach(b=>b.onclick=async()=>{const r=await (await fetch('/learn?label='+b.dataset.l,{method:'POST'})).json();
 L(b.dataset.l+': '+(r.note||('learned from '+r.frames+' frames')))});
$('bgb').onclick=async()=>{const r=await (await fetch('/background',{method:'POST'})).json();L('background: '+r.frames+' frames')};
$('bgv').onclick=async()=>{L('learning floor video…');const r=await (await fetch('/background?video=1',{method:'POST'})).json();L('background: '+r.frames+' frames from '+r.video)};
$('rst').onclick=async()=>{await fetch('/reset',{method:'POST'});L('brain reset (blank — learn background first)')};
$('vid').onclick=async()=>{L('training from video…');const r=await (await fetch('/reset?video=1',{method:'POST'})).json();L('video brain: bg '+r.background+' frames, shots '+JSON.stringify(r.shots||{}))};
$('arm').onclick=async()=>{const r=await (await fetch('/arm?on='+(armed?0:1),{method:'POST'})).json();armed=r.armed;
 $('arm').classList.toggle('on',armed);$('arm').textContent='Dog moves: '+(armed?'ON':'OFF (dry run)');$('dog').textContent=r.dog;L(r.dog)};
</script></body></html>"""

if __name__ == "__main__":
    try: print("restored:", BRAIN.restore(), flush=True)
    except FileNotFoundError: print("pretrained:", load_video_brain(BRAIN), flush=True); BRAIN.save()
    if O.move:
        DOG.arm(True)
    print(f"valence live: http://127.0.0.1:{O.port}/  dog={DOG.port}  {'ARMED' if DOG.armed else 'dry run'}")
    try:
        ThreadingHTTPServer(("127.0.0.1", O.port), H).serve_forever()
    finally:
        DOG.arm(False)
