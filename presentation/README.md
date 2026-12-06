# CRISPAI Boots — hackathon submission video + deck

Neuraffica "Fly Brain & Tiny Machines" BioCompute hackathon · team CRISPAI Boots · 2026-12-05

| File | What |
|---|---|
| `slides.html` | 8-slide 16:9 deck, fully self-contained (images inlined), works offline. ← → / click to navigate, `F` fullscreen, `#N` jumps to slide N. |
| `script.md` | ~400-word narration (slides 1–4, 6–8), one section per slide, with timings. **Single source for the voice-over.** |
| `boots-3min.mp4` | 1920×1080, 30 fps, H.264 + AAC, **2:54.4**, ~40 MB (CRF 25). Slide 4 ("How we trained Boots") plays 4 muted operator clips side by side; slide 5 is the live-demo segment from `BOOTS_CRISPAI.mov` (0:00–0:19 + 1:05–1:20) **with the operator's own voice**; slide 6 shows one muted clip. |
| `youtube.md` | Suggested YouTube title, description (repo link + key numbers) and chapter timestamps. Not uploaded. |
| `audio/sNN.aiff` | Per-slide narration (macOS `say`, voice **Samantha**, 190 wpm). No `s05`: slide 5 uses the clip's audio. |
| `build.sh` / `build/build.py` | Reproduces everything. `build/slides.src.html` is the deck source; `img/` its images. |

## Rebuild

```bash
./build.sh                      # inline -> render PNGs -> TTS -> video   (~35 s)
./build.sh --skip voice         # after editing slides only (keeps current audio)
./build.sh --voice "Ava (Premium)" --rate 170   # another installed voice (`say -v '?'`)
```

Needs: `ffmpeg`/`ffprobe`, macOS `say`, Python with Playwright + Chromium (uses
`/Volumes/WORK000_CRISPAI/ENVS/VANILLA/bin/python`; override with `PY=...`).
Clips are read from `../docket/videos/` (not copied here); which clip goes on which slide, and from
what second, is the `CLIPS` table at the top of `build/build.py`; the live-demo cuts (clip audio, no TTS) are the `DEMO` table. Each slide lasts exactly as long as
its audio (+0.35 s lead, +0.55 s tail), so audio and slides stay in sync. `build/timings.txt` lists the
resulting per-slide times; the build warns if the total goes over 3:00.

## Swapping in the operator's own voice

Record one file per slide and drop it in `audio/` as `s01.wav` … `s08.wav` (or `.m4a`).
A `.wav`/`.m4a` always wins over the TTS `.aiff` of the same number, and the voice step skips that
slide. Then run `./build.sh`. Slides you didn't record keep the TTS voice. Keep the total under
3:00: read the `script.md` text at a normal pace (it is ~2:54 at 190 wpm, including the 34 s demo segment).

## Sources for every number

All figures come from the project brief (results of `mb/live.py` valence tests, `eye/` FlyEye runs,
and the kit simulator); none were invented for the video. The honest caveat (logistic regression
0.73 vs fly circuit 0.49 at 5 shots) is on slide 8 on purpose.
