# Spec: eye/stimuli.py — synthetic looming-threat video clips (numpy only)

Write ONE Python 3.13 module `stimuli.py` using ONLY numpy (no torch, no cv2, no scipy).

## API (exact)
```python
CLASSES = ["none", "loom_left", "loom_center", "loom_right"]
KINDS = ["loom", "recede", "translate", "dim", "static", "noise"]
def make_clip(rng: np.random.Generator, kind: str, H: int = 24, W: int = 24, T: int = 20) -> tuple[np.ndarray, int, dict]:
    """Return (frames float32 [T,H,W] in 0..1, label int index into CLASSES, meta dict)."""
def make_batch(rng: np.random.Generator, n: int, H: int = 24, W: int = 24, T: int = 20,
               kinds: list[str] | None = None, p_loom: float = 0.5) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (X float32 [n,T,H,W], y int64 [n], kinds_used list[str]).
    If kinds is None: each sample is 'loom' with prob p_loom, else uniformly one of the 5 non-loom KINDS."""
```

## Background (every clip)
- Base luminance L0 ~ U(0.45, 0.75). Add a smooth random texture: sum of 3 random 2-D sinusoids
  (random freq 0.05..0.3 cycles/px, random phase/orientation), total amplitude ~ U(0.03, 0.12).
- Camera jitter: the whole background texture shifts by an integer offset that does a random walk
  (step in {-1,0,1} per frame with prob 0.3 of moving) — implement by sampling the texture on a larger
  canvas and cropping.
- Per-frame additive gaussian pixel noise sigma ~ U(0.005, 0.03). Clip result to [0,1].

## Object
A dark disk (luminance = background * U(0.0, 0.35)), soft edge (1-px linear ramp), anti-aliased via the
ramp. Disk center (cx, cy) and radius r(t) in pixels.

## Kinds (label in parentheses)
- `loom` (loom_left / loom_center / loom_right by final cx: cx < W/3 → left, > 2W/3 → right, else center):
  approaching object at constant speed: r(t) = R0 / (tc - t) scaled so r starts 0.5..1.5 px and reaches
  between 0.6*W and 1.2*W at the last frame (pick tc so that). cx ~ U(2, W-2), cy ~ U(H*0.25, H*0.75),
  may drift slightly (≤0.1 px/frame). Optionally start the loom at a random onset frame t0 in [0, T//3]
  (before onset no disk).
- `recede` (none): time-reversed loom (big → small).
- `translate` (none): constant radius U(2, 6) px, moves across the frame at 0.5..2 px/frame, any direction.
- `dim` (none): no disk; whole-frame luminance multiplied by a factor falling linearly from 1.0 to U(0.3, 0.6)
  over the clip (the classic looming confound: same total darkening, no expansion).
- `static` (none): constant disk of radius U(4, 10), fixed position (with camera jitter only).
- `noise` (none): background only.

`meta` = {"kind": kind, "cx": float, "cy": float, "r_final": float}.

## Quality
- Fully vectorised per frame (np.meshgrid once), make_batch(rng, 256) must run in < 2 s.
- Deterministic given rng. No global state. Include `if __name__ == "__main__":` that prints the class
  histogram of make_batch(np.random.default_rng(0), 512) and the per-kind mean luminance drop
  (first frame mean minus last frame mean) — loom and dim must both show a clear drop.
