#!/usr/bin/env python3
"""docket — FIREFLY's video docket: one place that stores every video of the hackathon, on this Mac.

  docket add <file|dir> ... [--note T] [--tag T]   copy videos in (dir = every video under it)
  docket list                                     what's in the docket
  docket serve [port]                             FIREFLY's own server: DISPLAY / · CONTROL /control ·
                                                  /docket/ (drag-and-drop upload) — loopback only
Storage (base-relative, inside the project):
  docket/videos/<sha8>-<name>   the videos themselves      (gitignored — never pushed)
  docket/thumbs/<sha8>.jpg      a poster frame each        (gitignored)
  docket/docket.json            the manifest: name, size, sha256, length, codec, added, note, tags (tracked)
Same bytes twice = one entry (sha256). Nothing leaves the machine: ffprobe + ffmpeg only.
"""
import hashlib, json, os, re, shutil, subprocess, sys, threading, time
from functools import partial
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))                      # 145-00-FIREFLY
UBER = os.path.join(os.path.dirname(ROOT), "XXX-XX-CRISPAI-UBER")   # base-relative sibling
D = os.path.join(ROOT, "docket")
VID, THUMB, INCOMING = os.path.join(D, "videos"), os.path.join(D, "thumbs"), os.path.join(D, ".incoming")
MANIFEST = os.path.join(D, "docket.json")
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi")
PORT = 8809
LOCK = threading.Lock()


def load():
    try:
        return json.load(open(MANIFEST))
    except (OSError, ValueError):
        return {"project": "FIREFLY", "videos": []}


def save(m):
    m["videos"].sort(key=lambda v: v["added"], reverse=True)
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    os.replace(tmp, MANIFEST)
    n, b = len(m["videos"]), sum(v["bytes"] for v in m["videos"])
    secs = sum(v.get("seconds") or 0 for v in m["videos"])
    with open(os.path.join(ROOT, "control.json"), "w") as f:          # cards on the CONTROL plane
        json.dump({"cards": [
            {"label": "Videos in docket", "value": str(n), "sub": f"{gb(b)} · {int(secs // 60)} min of footage"},
            {"label": "Last added", "value": (m["videos"][0]["name"][:28] if n else "—"),
             "sub": (m["videos"][0]["added"] if n else "drop videos on /docket/")}]}, f, indent=1)


def gb(b):
    return f"{b / 1e9:.2f} GB" if b >= 1e8 else f"{b / 1e6:.1f} MB"


def safe(name):
    base = re.sub(r"[^\w.\- ]+", "_", os.path.basename(name)).strip(" .") or "video"
    return base[:120]


def probe(path):
    try:
        j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                                       "-show_streams", path], capture_output=True, text=True, timeout=60).stdout)
        v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
        return {"seconds": round(float(j.get("format", {}).get("duration", 0)), 1),
                "codec": v.get("codec_name", ""), "w": v.get("width"), "h": v.get("height")}
    except Exception:
        return {"seconds": None, "codec": "", "w": None, "h": None}


def thumb(path, out, seconds):
    at = str(max(0.0, min(3.0, (seconds or 0) / 2)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", at, "-i", path, "-frames:v", "1",
                    "-vf", "scale=480:-2", out], capture_output=True, timeout=120)


def ingest(tmp, sha, name, note="", tags=()):
    """Move a fully-written temp file into the docket. Returns (entry, was_new)."""
    with LOCK:
        m = load()
        hit = next((v for v in m["videos"] if v["sha256"] == sha), None)
        if hit:
            os.remove(tmp)
            return hit, False
        fn = f"{sha[:8]}-{safe(name)}"
        dst = os.path.join(VID, fn)
        os.replace(tmp, dst)
    info = probe(dst)
    th = os.path.join(THUMB, sha[:8] + ".jpg")
    thumb(dst, th, info["seconds"])
    e = {"id": sha[:8], "name": safe(name), "file": f"videos/{fn}",
         "thumb": f"thumbs/{sha[:8]}.jpg" if os.path.isfile(th) else "", "bytes": os.path.getsize(dst),
         "sha256": sha, "added": time.strftime("%Y-%m-%d %H:%M"), "note": note, "tags": list(tags), **info}
    with LOCK:
        m = load()
        m["videos"].append(e)
        save(m)
    return e, True


def dirs():
    for p in (VID, THUMB, INCOMING):
        os.makedirs(p, exist_ok=True)


def add_file(src, note="", tags=()):
    dirs()
    h = hashlib.sha256()
    tmp = os.path.join(INCOMING, f"{os.getpid()}-{time.time_ns()}")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        for buf in iter(lambda: fi.read(1 << 20), b""):
            h.update(buf)
            fo.write(buf)
    return ingest(tmp, h.hexdigest(), src, note, tags)


# ---------- server: the shared planes Handler + an upload endpoint ----------
def serve(port=PORT):
    sys.path.insert(0, os.path.join(UBER, "local-tools", "planes"))
    import serve as shared  # noqa: E402  (UBER local-tools/planes/serve.py — Range, planes, brand css)
    dirs()

    class H(shared.Handler):
        cfg = {"key": "firefly", "port": str(port), "folder": ROOT, "display": "plan/",
               "title": "FIREFLY (Fly Brain hackathon)", "joblist": [("docket", "[d]ocket.py serve")]}

        def do_POST(self):
            u = urlsplit(self.path)
            if u.path != "/api/docket/upload":
                return self.send_error(404)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            name = unquote(q.get("name", "video.mp4"))
            if not name.lower().endswith(VIDEO_EXT):
                return self.reply(415, {"error": f"not a video ({', '.join(VIDEO_EXT)})"})
            left = int(self.headers.get("Content-Length") or 0)
            if left <= 0:
                return self.reply(411, {"error": "empty upload"})
            h, tmp = hashlib.sha256(), os.path.join(INCOMING, f"up-{time.time_ns()}")
            try:
                with open(tmp, "wb") as f:
                    while left > 0:
                        buf = self.rfile.read(min(1 << 20, left))
                        if not buf:
                            raise IOError("upload cut short")
                        h.update(buf)
                        f.write(buf)
                        left -= len(buf)
            except Exception as ex:
                if os.path.exists(tmp):
                    os.remove(tmp)
                return self.reply(400, {"error": str(ex)})
            tags = [t.strip() for t in q.get("tags", "").split(",") if t.strip()]
            e, new = ingest(tmp, h.hexdigest(), name, q.get("note", ""), tags)
            self.reply(200, {"new": new, "video": e})

        def reply(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    meter = shared.planes.GpuMeter(os.path.join(shared.CACHE, "firefly", "gpu.jsonl"), busy=lambda: False)
    H.meter = meter
    srv = ThreadingHTTPServer(("127.0.0.1", port), partial(H, directory=ROOT))
    print(f"docket: FIREFLY on http://127.0.0.1:{port}/  ·  docket http://127.0.0.1:{port}/docket/", flush=True)
    srv.serve_forever()


def main(a):
    cmd = a[0] if a else "list"
    if cmd == "serve":
        return serve(int(a[1]) if len(a) > 1 else PORT)
    if cmd == "add":
        note = a[a.index("--note") + 1] if "--note" in a else ""
        tags = [a[i + 1] for i, x in enumerate(a) if x == "--tag"]
        skip = {i + 1 for i, x in enumerate(a) if x in ("--note", "--tag")}
        paths = [x for i, x in enumerate(a[1:], 1) if i not in skip and x not in ("--note", "--tag")]
        files = []
        for p in paths:
            if os.path.isdir(p):
                files += sorted(os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f.lower().endswith(VIDEO_EXT))
            elif os.path.isfile(p):
                files.append(p)
            else:
                print(f"docket: no such file {p}", file=sys.stderr)
        for f in files:
            e, new = add_file(f, note, tags)
            print(f"{'added ' if new else 'already'}  {e['id']}  {e['name']}  {gb(e['bytes'])}  {e.get('seconds') or '?'}s")
        return
    if cmd == "list":
        m = load()
        for v in m["videos"]:
            print(f"{v['id']}  {v['added']}  {gb(v['bytes']):>9}  {str(v.get('seconds') or '?'):>7}s  {v['name']}  {v.get('note', '')}")
        print(f"— {len(m['videos'])} video(s) · {gb(sum(v['bytes'] for v in m['videos']))}")
        return
    print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
