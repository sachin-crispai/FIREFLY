import numpy as np

CLASSES = ["none", "loom_left", "loom_center", "loom_right"]
KINDS = ["loom", "recede", "translate", "dim", "static", "noise"]
# out-of-distribution knobs for evaluation only (training uses the defaults)
OOD = {"bright": False, "noise_mult": 1.0, "rf_scale": 1.0}

def _make_background(rng: np.random.Generator, H: int, W: int) -> np.ndarray:
    L0 = rng.uniform(0.45, 0.75)
    # Generate 3 random sinusoids
    freqs = rng.uniform(0.05, 0.3, (3,))
    phases = rng.uniform(0, 2*np.pi, (3,))
    orientations = rng.uniform(0, 2*np.pi, (3,))
    amplitudes = rng.uniform(0.03, 0.12, (3,))
    
    # Create coordinate grids
    y, x = np.ogrid[:H, :W]
    
    texture = np.zeros((H, W))
    for i in range(3):
        kx = freqs[i] * np.cos(orientations[i])
        ky = freqs[i] * np.sin(orientations[i])
        texture += amplitudes[i] * np.sin(kx * x + ky * y + phases[i])
    
    return L0 + texture

def _make_jittered_background(rng: np.random.Generator, H: int, W: int, T: int) -> np.ndarray:
    # Make a larger canvas to allow for jittering
    pad = 5
    H_pad, W_pad = H + 2*pad, W + 2*pad
    
    bg = _make_background(rng, H_pad, W_pad)
    
    # Generate jitter offsets (random walk)
    offsets = np.zeros((T, 2), dtype=int)
    for t in range(1, T):
        move = rng.choice([-1, 0, 1], size=2, p=[0.15, 0.7, 0.15])
        offsets[t] = np.clip(offsets[t-1] + move, -pad, pad)
    
    # Apply jitter
    frames = []
    for t in range(T):
        ox, oy = offsets[t]
        cropped = bg[pad+ox:pad+H+ox, pad+oy:pad+W+oy]
        frames.append(cropped)
    
    return np.stack(frames)

def _make_disk_frame(bg: np.ndarray, cx: float, cy: float, r: float, c: float = 0.8) -> np.ndarray:
    H, W = bg.shape
    y, x = np.ogrid[:H, :W]
    
    # Distance from center
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    
    # Soft edge with 1-px linear ramp
    edge_width = 1.0
    disk = np.clip(r + 0.5 - dist, 0.0, 1.0)   # 1-px linear ramp (anti-aliased)
    disk = bg * (1.0 - disk * c)                # c = per-clip contrast (object lum = bg*(1-c))
    
    return disk

def make_clip(rng: np.random.Generator, kind: str, H: int = 24, W: int = 24, T: int = 20) -> tuple[np.ndarray, int, dict]:
    bg_frames = _make_jittered_background(rng, H, W, T)
    c = rng.uniform(0.65, 1.0)
    if OOD["bright"]:
        c = -c * 0.6                                  # object BRIGHTER than background (never seen in training)
    
    meta = {"kind": kind, "cx": 0.0, "cy": 0.0, "r_final": 0.0}
    
    if kind == "noise":
        frames = bg_frames
        label = 0
    elif kind == "static":
        r = rng.uniform(4, 10)
        cx = rng.uniform(2, W-2)
        cy = rng.uniform(H*0.25, H*0.75)
        
        frames = []
        for t in range(T):
            frame = _make_disk_frame(bg_frames[t], cx, cy, r, c)
            frames.append(frame)
        
        frames = np.stack(frames)
        label = 0
        meta["cx"] = cx
        meta["cy"] = cy
        meta["r_final"] = r
    elif kind == "translate":
        r = rng.uniform(2, 6)
        cx = rng.uniform(2, W-2)
        cy = rng.uniform(H*0.25, H*0.75)
        
        # Move direction and speed
        dx = rng.uniform(0.5, 2)
        dy = rng.uniform(0.5, 2)
        if rng.random() < 0.5:
            dx = -dx
        if rng.random() < 0.5:
            dy = -dy
        
        frames = []
        for t in range(T):
            cx_t = cx + t * dx
            cy_t = cy + t * dy
            frame = _make_disk_frame(bg_frames[t], cx_t, cy_t, r, c)
            frames.append(frame)
        
        frames = np.stack(frames)
        label = 0
        meta["cx"] = cx
        meta["cy"] = cy
        meta["r_final"] = r
    elif kind == "dim":
        # Linearly decrease luminance from 1.0 to U(0.3, 0.6)
        factor = rng.uniform(0.1, 0.55)
        fade = np.linspace(1.0, factor, T)
        
        frames = []
        for t in range(T):
            frame = bg_frames[t] * fade[t]
            frames.append(frame)
        
        frames = np.stack(frames)
        label = 0
        meta["cx"] = 0.0
        meta["cy"] = 0.0
        meta["r_final"] = 0.0
    elif kind in ["loom", "recede"]:
        # Parameters for loom/recede
        R0 = rng.uniform(0.5, 1.5)  # Initial radius
        
        # Final radius is between 0.6*W and 1.2*W
        r_final = rng.uniform(0.6 * W, 1.2 * W) * OOD["rf_scale"]
        
        t0 = int(rng.integers(0, T // 3 + 1))
        # constant-speed approach: r(t) = R0*(tc-t0)/(tc-t), with r(T-1) = r_final
        tc = (r_final * (T - 1) - R0 * t0) / (r_final - R0)
        cx = rng.uniform(2, W-2)
        cy = rng.uniform(H*0.25, H*0.75)
        cy_drift = np.cumsum(rng.uniform(-0.1, 0.1, (T,)))
        radii = np.array([R0 * (tc - t0) / (tc - t) if t >= t0 else 0.0 for t in range(T)])
        if kind == "recede":
            radii = radii[::-1].copy()
        r_func = lambda t: radii[t]
        if kind == "recede":
            t0 = 0
        frames = []
        for t in range(T):
            if radii[t] <= 0:
                frame = bg_frames[t]
            else:
                r_t = r_func(t)
                cy_t = cy + cy_drift[t]
                frame = _make_disk_frame(bg_frames[t], cx, cy_t, r_t, c)
            frames.append(frame)
        
        frames = np.stack(frames)
        
        # Determine class
        if kind == "recede":
            label = 0
        elif cx < W / 3:
            label = 1  # loom_left
        elif cx > 2 * W / 3:
            label = 3  # loom_right
        else:
            label = 2  # loom_center
            
        meta["cx"] = cx
        meta["cy"] = cy
        meta["r_final"] = r_final
    else:
        raise ValueError(f"Unknown kind: {kind}")
    
    # Add noise
    noise_sigma = rng.uniform(0.005, 0.03, (T, 1, 1)) * OOD["noise_mult"]
    frames += rng.normal(0, noise_sigma, frames.shape)
    frames = np.clip(frames, 0, 1).astype(np.float32)
    
    return frames, label, meta

def make_batch(rng: np.random.Generator, n: int, H: int = 24, W: int = 24, T: int = 20,
               kinds: list[str] | None = None, p_loom: float = 0.5) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if kinds is None:
        # Sample kind for each sample
        kinds_used = []
        for _ in range(n):
            if rng.random() < p_loom:
                kinds_used.append("loom")
            else:
                kinds_used.append(rng.choice(["recede", "translate", "dim", "static", "noise"]))
    else:
        # Uniformly sample from provided list
        kinds_used = [rng.choice(kinds) for _ in range(n)]
    
    X_list = []
    y_list = []
    
    for kind in kinds_used:
        frames, label, _ = make_clip(rng, kind, H, W, T)
        X_list.append(frames)
        y_list.append(label)
    
    X = np.stack(X_list)
    y = np.array(y_list, dtype=np.int64)
    
    return X, y, kinds_used

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, y, kinds_used = make_batch(rng, 512)
    
    # Print class histogram
    hist = np.bincount(y, minlength=len(CLASSES))
    print("Class histogram:", hist)
    
    # Compute mean luminance drop per kind
    drops = {}
    for kind in KINDS:
        if kind == "noise":
            continue
        mask = [k == kind for k in kinds_used]
        if not any(mask):
            continue
        X_kind = X[mask]
        first_mean = np.mean(X_kind[:, 0])
        last_mean = np.mean(X_kind[:, -1])
        drops[kind] = first_mean - last_mean
    
    print("Mean luminance drop per kind:")
    for k, v in drops.items():
        print(f"  {k}: {v:.4f}")
