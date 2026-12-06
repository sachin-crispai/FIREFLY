"""dogd — the one process that owns the Bittle X: exclusive serial lock, live telemetry, every control.

    cd flybrain && uv run python ../dog/dogd.py [--port /dev/cu.usbmodem…] [--http 8812] [--mock]

Exclusive control:
  * the serial port is opened once and locked with TIOCEXCL — no other program (probe, bridge,
    Petoi desktop app, a second dogd) can open it while dogd runs;
  * every command needs the owner key (dog/.owner-key, mode 600). `bin/firefly dog` opens the
    panel with the key; anyone else who opens the page gets a read-only view;
  * HTTP binds to 127.0.0.1 only and checks the Host header.
Not covered: Bluetooth. The dog also advertises BLE; a phone app could pair over it.
"""
from __future__ import annotations

import argparse, fcntl, glob, json, os, secrets, sys, termios, threading, time, traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from flybrain_edge.bittle import Bittle, open_transport
from flybrain_edge.bittle import protocol as P

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
KEYF, EYE, BUSY = HERE / ".owner-key", ROOT / "eye/out/escape.json", ROOT / "results/.busy"
LOG = ROOT / "results/dog-commands.jsonl"

a = argparse.ArgumentParser()
a.add_argument("--port"); a.add_argument("--http", type=int, default=8812); a.add_argument("--mock", action="store_true")
a.add_argument("--imu-hz", type=float, default=8.0, help="0 = no IMU polling (frees the line for moves)")
a.add_argument("--expect", help="firmware version our dog reports (e.g. B10_260717) — refuse any other robot")
a.add_argument("--ble", help="Bluetooth name, e.g. Bittle61_SSP (our dog) — no USB cable needed")
O = a.parse_args()

GAITS = {"wk", "tr", "cr", "bk", "vt", "rn", "bd", "ph", "jp", "mh"}  # prefixes that keep walking until told otherwise


def is_gait(name: str) -> bool:
    return name[:2] in GAITS and len(name) > 2


def owner_key() -> str:
    if KEYF.exists() and KEYF.read_text().strip():
        return KEYF.read_text().strip()
    k = secrets.token_urlsafe(18)
    KEYF.write_text(k); os.chmod(KEYF, 0o600)
    return k


KEY = owner_key()
S = {  # everything the panel shows
    "connected": False, "port": None, "model": None, "version": None, "exclusive": False, "error": None,
    "mode": "idle", "mode_since": time.time(), "last_skill": None, "balance": False,
    "imu": None, "imu_hist": deque(maxlen=150), "joints": None, "joints_t": 0, "voltage": None, "voltage_t": 0,
    "low_power": None, "cmds": deque(maxlen=40), "lines": deque(maxlen=60),
    "bridge": {"on": False, "move": False, "back_s": 1.0, "gap": 3.0, "escapes": 0, "last": None},
    "auto_joints": True, "started": time.time(),
}
bot: Bittle | None = None
LOCK = threading.RLock()


def note(op: str, ok: bool, detail: str = "") -> dict:
    e = {"t": time.time(), "op": op, "ok": ok, "detail": detail[:200]}
    S["cmds"].appendleft(e)
    try:
        with open(LOG, "a") as f: f.write(json.dumps(e) + "\n")
    except OSError: pass
    return e


def pick_port() -> str | None:
    if O.port: return O.port
    ps = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*") + glob.glob("/dev/cu.wchusbserial*"),
                key=lambda q: q.rsplit("usbmodem", 1)[-1].isdigit())  # Espressif JTAG (the XIAO) = all-digit name, last
    return ps[0] if ps else None


def lock_exclusive(b: Bittle) -> bool:
    ser = getattr(b.transport, "_ser", None)
    if ser is None: return False
    fcntl.ioctl(ser.fileno(), termios.TIOCEXCL)
    return True


def connect() -> None:
    global bot
    with LOCK:
        if bot is not None:
            try: bot.close(rest=False)
            except Exception: pass
            bot = None
        S.update(connected=False, exclusive=False, error=None)
        port = None if (O.mock or O.ble) else pick_port()
        if not O.mock and not O.ble and not port:
            S["error"] = "no USB serial port — plug the dog's USB-C cable in and switch the battery on"; return
        try:
            b = Bittle(open_transport(mock=O.mock, port=port, ble=O.ble))
            b.connect()
            if O.expect and b.version != O.expect:      # wrong robot (BLE names can collide) — never drive it
                try: b.close(rest=False)
                except Exception: pass
                raise RuntimeError(f"connected robot reports {b.model} {b.version}, not {O.expect} — NOT our dog, disconnected")
            S["exclusive"] = O.mock or bool(O.ble) or lock_exclusive(b)   # BLE: one central at a time anyway
            b.add_sample_listener(on_imu)
            if O.imu_hz > 0: b.poll_imu(rate_hz=O.imu_hz)
            bot = b
            S.update(connected=True, port=port or (f"BLE {O.ble}" if O.ble else "mock"), model=b.model, version=b.version, mode="idle", mode_since=time.time())
            if not O.mock: BUSY.parent.mkdir(exist_ok=True); BUSY.write_text(f"dogd {os.getpid()}\n")  # dogwatch pauses
            note("connect", True, f"{port} · {b.model} {b.version} · exclusive={S['exclusive']}")
        except Exception as e:  # noqa: BLE001
            S["error"] = f"{type(e).__name__}: {e}"; note("connect", False, S["error"])


def on_imu(s) -> None:
    S["imu"] = {"yaw": s.yaw_deg, "pitch": s.pitch_deg, "roll": s.roll_deg, "t": time.time()}
    S["imu_hist"].append((round(time.time(), 2), round(s.yaw_deg, 1), round(s.pitch_deg, 1), round(s.roll_deg, 1)))


def telemetry() -> None:
    nj = nv = 0.0
    while True:
        time.sleep(0.3)
        b = bot
        if b is None or not b.connected:
            continue
        try:
            with b._cv:
                S["lines"].clear(); S["lines"].extend(t for _, t in list(b.recent_lines)[-60:])
            S["low_power"] = b.low_power
            idle = S["mode"] != "gait"  # 'j'/'P' may interrupt a running gait: only read while still
            now = time.time()
            if idle and S["auto_joints"] and now > nj:
                j = b.read_joints(timeout=1.0)
                if j: S["joints"], S["joints_t"] = j, now
                nj = now + 1.5
            if idle and now > nv:
                v = b.read_voltage(timeout=1.0)
                if v is not None: S["voltage"], S["voltage_t"] = v, now
                nv = now + 20
        except Exception as e:  # noqa: BLE001
            S["error"] = f"telemetry: {e}"


def bridge_loop() -> None:
    prev, last = False, 0.0
    while True:
        time.sleep(0.05)
        br = S["bridge"]
        if not br["on"] or bot is None:
            prev = False; continue
        try: e = json.loads(EYE.read_text())
        except Exception: continue
        esc = time.time() - e.get("t", 0) < 1.5 and bool(e.get("escape"))
        if esc and not prev and time.time() - last > br["gap"]:
            last = time.time(); br["escapes"] += 1; br["last"] = {"t": last, "dir": e.get("dir"), "threat": e.get("threat")}
            note("flyeye-escape", True, f"{e.get('dir')} threat {e.get('threat', 0):.2f} · move={br['move']}")
            if br["move"]:
                set_mode("gait", "bkF"); bot.skill("bkF", wait=False); time.sleep(br["back_s"])
                bot.skill(P.SKILL_STAND, wait=False); set_mode("posture", "up")
        prev = esc


def set_mode(m: str, skill: str | None = None) -> None:
    S.update(mode=m, mode_since=time.time())
    if skill: S["last_skill"] = skill


def do(c: dict) -> dict:
    op = c.get("op")
    if op == "reconnect":
        connect(); return {"ok": S["connected"], "detail": S["error"] or "connected"}
    if op == "auto_joints":
        S["auto_joints"] = bool(c.get("on")); return note(op, True, str(S["auto_joints"]))
    if op == "bridge":
        br = S["bridge"]
        for k in ("on", "move"):
            if k in c: br[k] = bool(c[k])
        for k in ("back_s", "gap"):
            if k in c: br[k] = max(0.2, min(5.0, float(c[k])))
        return note(op, True, json.dumps({k: br[k] for k in ("on", "move", "back_s", "gap")}))
    b = bot
    if b is None or not b.connected:
        return note(op or "?", False, "dog not connected")
    if op in ("stop", "rest"):
        if op == "stop": S["bridge"]["on"] = False
        b.forget_joint_targets(); b.flush_commands(timeout=3)
        b.rest(); set_mode("rest", "rest"); return note(op, True, "rest posture, servos off")
    if op == "stand":
        b.stand(balance=bool(c.get("balance"))); S["balance"] = bool(c.get("balance")); set_mode("posture", "up")
        return note(op, True, f"balance {'on' if S['balance'] else 'off'}")
    if op == "balance":
        on = bool(c.get("on")); r = b.send(((P.GYRO_BALANCE_ON if on else P.GYRO_BALANCE_OFF) + "\n").encode(), echo="g", timeout=1.0)
        S["balance"] = on; return note(op, r is not None, "on" if on else "off")
    if op == "skill":
        name = "".join(ch for ch in str(c.get("name", "")) if ch.isalnum())[:12]
        if not name: return note(op, False, "no skill name")
        ok = b.skill(name, wait=True, timeout=5.0)
        set_mode("gait" if is_gait(name) else ("rest" if name == "rest" else "posture"), name)
        return note(f"skill {name}", ok, "ok" if ok else "no echo — the firmware may not know this skill")
    if op == "joint":
        i, deg = int(c["i"]), float(c["deg"]); sent = b.set_joint(i, deg)
        if S["mode"] == "gait": set_mode("posture")
        return note(f"joint {i}", True, f"{sent}°")
    if op == "joints_read":
        j = b.read_joints(timeout=1.5)
        if j: S["joints"], S["joints_t"] = j, time.time()
        return note(op, j is not None, json.dumps(j) if j else "no reply")
    if op == "voltage":
        v = b.read_voltage(); S["voltage"], S["voltage_t"] = v, time.time()
        return note(op, v is not None, f"{v} V" if v is not None else "firmware did not report")
    if op == "raw":
        text = str(c.get("text", "")).strip()[:120]
        if not text: return note(op, False, "empty")
        lines = b.send((text + "\n").encode(), echo=text[0], timeout=2.0)
        if text[0] == "k": set_mode("gait" if is_gait(text[1:]) else "posture", text[1:])
        return note(f"raw {text}", lines is not None, " | ".join((lines or [])[-6:]) or "no echo")
    return note(str(op), False, "unknown op")


def state(owner: bool) -> dict:
    eye = None
    try:
        e = json.loads(EYE.read_text()); e["age"] = round(time.time() - e.get("t", 0), 1); eye = e
    except Exception: pass
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))
    xiao = [p for p in ports if p.rsplit("usbmodem", 1)[-1].isdigit()]
    out = {k: (list(v) if isinstance(v, deque) else v) for k, v in S.items()}
    out.update(owner=owner, now=time.time(), eye=eye, ports=ports, xiao=xiao, pid=os.getpid(),
               stats=(bot.stats.__dict__ if bot else None), queue=(bot._cmd_q.qsize() if bot else 0),
               limits=(bot.limits if bot else P.FIRMWARE_ANGLE_LIMITS))
    return out


PAGE = (HERE / "panel.html")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def _owner(self) -> bool:
        return secrets.compare_digest(self.headers.get("X-Dog-Key", ""), KEY)

    def _send(self, code: int, body, ctype="application/json") -> None:
        b = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if not self._host_ok(): return self._send(403, {"error": "host"})
        if self.path.startswith("/api/state"): return self._send(200, state(self._owner()))
        if self.path in ("/", "/index.html") or self.path.startswith("/?"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._host_ok(): return self._send(403, {"error": "host"})
        if not self._owner(): return self._send(403, {"ok": False, "detail": "read-only: you do not hold the owner key"})
        try:
            c = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if c.get("op") == "stop": r = do(c)  # STOP never waits behind another command
            else:
                with LOCK: r = do(c)
            self._send(200, r)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc(); self._send(500, note("error", False, f"{type(e).__name__}: {e}"))


def main() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", O.http), H)  # bind first: never grab the dog if the port is taken
    connect()
    for f in (telemetry, bridge_loop): threading.Thread(target=f, daemon=True).start()
    print(f"dogd: http://127.0.0.1:{O.http}/  port={S['port']} exclusive={S['exclusive']} err={S['error']}", flush=True)
    try: srv.serve_forever()
    finally:
        if bot:
            try: bot.close(rest=True)
            except Exception: pass
        if BUSY.exists() and BUSY.read_text().startswith("dogd"): BUSY.unlink()


if __name__ == "__main__":
    sys.exit(main())
