#!/usr/bin/env python3
"""Build the CRISPAI Boots deck + 3-minute video.

Steps (each can be skipped with flags; see --help):
  1. inline   build/slides.src.html + img/*  -> slides.html (self-contained, offline)
  2. render   slides.html -> build/png/sNN.png (1920x1080, headless Chromium via Playwright)
  3. voice    script.md narration -> audio/sNN.aiff (macOS `say`), unless audio/sNN.(wav|m4a|aiff)
              was supplied by a human (see README: "operator voice")
  4. video    per-slide segments (still slide, or slide + operator clip on the right) -> boots-3min.mp4
"""
import argparse, base64, json, mimetypes, os, re, subprocess, sys
from pathlib import Path

P = Path(__file__).resolve().parent.parent           # presentation/
ROOT = P.parent                                      # 145-00-FIREFLY/
VID = ROOT / "docket" / "videos"
W, H = 1920, 1080
MEDIA_W = 608                                        # 405 css px * 1.5 -> right-hand media column

# slide number -> (clip file, start seconds). Clips are portrait iPhone video; muted, narration on top.
# Each entry: (clip, start s, x, y, w, h) in 1920x1080 output pixels (= css px * 1.5).
RIGHT = (W - MEDIA_W, 0, MEDIA_W, H)                          # right-hand media column
STEP = lambda i: (int((64 + i * 294) * 1.5), 252, 411, 534)   # slide-4 strip boxes (css 274x356 @ top 168)
CLIPS = {
    4: [("IMG_8540.MOV", 3.0) + STEP(0),   # 1 floor background
        ("IMG_8541.mov", 12.0) + STEP(1),  # 2 show + click
        ("IMG_8542.mov", 2.0) + STEP(2),   # 3 the pen
        ("IMG_8544.mov", 0.0) + STEP(3)],  # 4 home mat
    6: [("IMG_8542.mov", 2.0) + RIGHT],    # the pen
}
# Demo segments: the clip's own audio (operator's voice) replaces TTS; slide length = sum of the cuts.
DEMO = {
    5: ("BOOTS_CRISPAI.mov", [(0.0, 19.0),    # intro: Boots, treats, hates oranges; mat -> pizza/cup/orange on suitcase
                              (65.0, 80.0)],  # laptop relays commands; training camera = Boots's eye
        RIGHT),
}
LEAD, TAIL = 0.35, 0.55          # silence before / after each slide's narration

def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)

def dur(f):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())

def narration():
    secs, cur = {}, None
    for line in (P / "script.md").read_text().splitlines():
        m = re.match(r"^## Slide (\d+)", line)
        if m:
            cur = int(m.group(1)); secs[cur] = []; continue
        if cur is None or not line.strip() or line.lstrip()[:1] in "#_`":
            continue
        secs[cur].append(line.strip())
    return {k: " ".join(v) for k, v in secs.items()}

def inline():
    html = (P / "build" / "slides.src.html").read_text()
    def rep(m):
        f = P / m.group(1)
        mt = mimetypes.guess_type(f.name)[0] or "image/jpeg"
        return 'src="data:%s;base64,%s"' % (mt, base64.b64encode(f.read_bytes()).decode())
    (P / "slides.html").write_text(re.sub(r'src="(img/[^"]+)"', rep, html))
    print("inline: slides.html", (P / "slides.html").stat().st_size // 1024, "KB")

def render(n):
    from playwright.sync_api import sync_playwright
    out = P / "build" / "png"; out.mkdir(parents=True, exist_ok=True)
    url = (P / "slides.html").as_uri() + "?render"
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        pg = b.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
        for k in range(1, n + 1):
            pg.goto(url + "#%d" % k); pg.wait_for_timeout(250)
            pg.evaluate("show(%d)" % (k - 1)); pg.wait_for_timeout(150)
            pg.screenshot(path=str(out / ("s%02d.png" % k)))
        b.close()
    print("render: %d slides -> build/png" % n)

def voice(texts, v, rate):
    a = P / "audio"; a.mkdir(exist_ok=True)
    for k, t in texts.items():
        if k in DEMO or not t.strip():
            print("voice: s%02d uses the clip's own audio" % k); continue
        human = [a / ("s%02d.%s" % (k, e)) for e in ("wav", "m4a")]
        if any(f.exists() for f in human):
            print("voice: s%02d uses operator recording" % k); continue
        txt = P / "build" / ("s%02d.txt" % k); txt.write_text(t)
        sh(["say", "-v", v, "-r", str(rate), "-o", str(a / ("s%02d.aiff" % k)), "-f", str(txt)])
    print("voice: done (%s @ %d wpm)" % (v, rate))

def audio_for(k):
    for e in ("wav", "m4a", "aiff"):
        f = P / "audio" / ("s%02d.%s" % (k, e))
        if f.exists(): return f
    raise SystemExit("missing audio for slide %d" % k)

def video(n, out_name):
    seg = P / "build" / "seg"; seg.mkdir(parents=True, exist_ok=True)
    enc = ["-c:v", "libx264", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p", "-r", "30",
           "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
    lst, t, timings = [], 0.0, []
    for k in range(1, n + 1):
        png = P / "build" / "png" / ("s%02d.png" % k)
        aud = None if k in DEMO else audio_for(k)
        d = round(LEAD + dur(aud) + TAIL, 2) if aud else 0
        af = "[a0]adelay=%d:all=1,apad,atrim=0:%s,aformat=sample_rates=48000:channel_layouts=stereo[a]" % (int(LEAD * 1000), d)
        o = seg / ("s%02d.mp4" % k)
        if k in DEMO:
            clip, cuts, (x, y, w, h) = DEMO[k]
            ins, parts = [], ["[0:v]scale=%d:%d,setsar=1[bg]" % (W, H)]
            for j, (a0, a1) in enumerate(cuts, 1):
                ins += ["-ss", str(a0), "-t", str(a1 - a0), "-i", str(VID / clip)]
                parts.append("[%d:v]scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,setsar=1,fps=30,setpts=PTS-STARTPTS[v%d]" % (j, w, h, w, h, j))
                parts.append("[%d:a:0]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a%d]" % (j, j))
            nc = len(cuts)
            parts.append("".join("[v%d][a%d]" % (j, j) for j in range(1, nc + 1)) + "concat=n=%d:v=1:a=1[cv][ca]" % nc)
            parts.append("[bg][cv]overlay=%d:%d:shortest=1,fps=30[v]" % (x, y))
            parts.append("[ca]highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a]")
            d = round(sum(b - a for a, b in cuts), 2)
            cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-t", str(d), "-i", str(png)] + ins + [
                   "-filter_complex", ";".join(parts), "-map", "[v]", "-map", "[a]", "-t", str(d)] + enc + [str(o)]
        elif k in CLIPS:
            ins, parts, last = [], ["[0:v]scale=%d:%d,setsar=1[b0]" % (W, H)], "b0"
            for j, (clip, ss, x, y, w, h) in enumerate(CLIPS[k], 1):
                ins += ["-stream_loop", "-1", "-ss", str(ss), "-i", str(VID / clip)]
                parts.append("[%d:v]scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,setsar=1[c%d]" % (j, w, h, w, h, j))
                parts.append("[%s][c%d]overlay=%d:%d[b%d]" % (last, j, x, y, j)); last = "b%d" % j
            na = len(CLIPS[k]) + 1
            fc = ";".join(parts) + ";[%s]fps=30[v];[%d:a]anull[a0];%s" % (last, na, af)
            cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-t", str(d), "-i", str(png)] + ins + ["-i", str(aud),
                   "-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-t", str(d)] + enc + [str(o)]
        else:
            fc = "[0:v]scale=%d:%d,setsar=1,fps=30[v];[1:a]anull[a0];%s" % (W, H, af)
            cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-t", str(d), "-i", str(png), "-i", str(aud),
                   "-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-t", str(d)] + enc + [str(o)]
        sh(cmd)
        timings.append("slide %d  %d:%05.2f-%d:%05.2f  (%.1fs)%s" % (k, t // 60, t % 60, (t + d) // 60, (t + d) % 60, d,
                       ("  demo " + DEMO[k][0] + " " + ",".join("%g-%g" % c for c in DEMO[k][1])) if k in DEMO else
                       "  clips " + ",".join(c[0] for c in CLIPS[k]) if k in CLIPS else ""))
        t += d; lst.append("file '%s'" % o)
    (seg / "list.txt").write_text("\n".join(lst) + "\n")
    final = P / out_name
    sh(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(seg / "list.txt"),
        "-c", "copy", "-movflags", "+faststart", str(final)])
    total = dur(final)
    timings.append("TOTAL %.1fs" % total)
    (P / "build" / "timings.txt").write_text("\n".join(timings) + "\n")
    print("\n".join(timings))
    if total > 180: print("WARNING: over 3:00 — raise --rate or trim script.md", file=sys.stderr)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="Samantha")
    ap.add_argument("--rate", type=int, default=190)
    ap.add_argument("--skip", default="", help="comma list of steps to skip: inline,render,voice,video")
    ap.add_argument("--out", default="boots-3min.mp4")
    a = ap.parse_args(); skip = set(filter(None, a.skip.split(",")))
    texts = narration(); n = max(texts)
    if "inline" not in skip: inline()
    if "render" not in skip: render(n)
    if "voice" not in skip: voice(texts, a.voice, a.rate)
    if "video" not in skip: video(n, a.out)
