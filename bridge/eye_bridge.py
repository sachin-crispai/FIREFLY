"""eye_bridge — Plan B: FlyEye (webcam, eye/out/escape.json) → Bittle walks back over USB.
  uv run --project flybrain python bridge/eye_bridge.py --port /dev/cu.usbmodem… [--move] [--back-s 1.0] [--gap 3]
Without --move it only logs what it would do (dog stays still). Writes plan/bridge.json + results/eye-bridge.jsonl."""
import argparse, json, os, time
from flybrain_edge.bittle import Bittle, open_transport
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EYE, ST, LOG, BUSY = (os.path.join(R, p) for p in ("eye/out/escape.json", "plan/bridge.json", "results/eye-bridge.jsonl", "results/.busy"))
a = argparse.ArgumentParser(); a.add_argument("--port"); a.add_argument("--move", action="store_true")
a.add_argument("--back-s", type=float, default=1.0); a.add_argument("--gap", type=float, default=3.0); a.add_argument("--duration", type=float, default=0)
o = a.parse_args()
open(BUSY, "w").close()
import glob; o.port = o.port or (sorted(glob.glob("/dev/cu.usbmodem*"), key=lambda q: q[16:].isdigit()) or [None])[0]  # XIAO eye (Espressif JTAG, all-digit name) sorts last
bot = Bittle(open_transport(port=o.port)); bot.connect()
if o.move: bot.stand()
n, last, prev, t0 = 0, 0.0, False, time.time()
def status(s, e=None):
    json.dump({"at": time.strftime("%H:%M:%S"), "state": s, "escapes": n, "move": o.move, "eye": e}, open(ST + ".tmp", "w")); os.replace(ST + ".tmp", ST)
try:
    while not o.duration or time.time() - t0 < o.duration:
        try: e = json.load(open(EYE))
        except Exception: e = None
        fresh = e and time.time() - e.get("t", 0) < 1.5
        esc = bool(fresh and e.get("escape"))
        if esc and not prev and time.time() - last > o.gap:
            n += 1; last = time.time()
            with open(LOG, "a") as f: f.write(json.dumps({"t": last, "eye": e, "moved": o.move}) + "\n")
            status(f"ESCAPE ({e.get('dir')})", e)
            if o.move:
                bot.skill("bkF", wait=False); time.sleep(o.back_s); bot.stand()
        prev = esc
        status("watching camera" if fresh else "no camera frames — open :8810 and press Start camera", e)
        time.sleep(0.05)
finally:
    try: bot.rest()
    except Exception: pass
    os.path.exists(BUSY) and os.remove(BUSY); status("stopped")
