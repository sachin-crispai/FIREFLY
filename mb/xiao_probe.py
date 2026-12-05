"""xiao_probe — measure what the XIAO-Sense BLE camera actually delivers: fps, bytes/frame, bitrate,
resolution, BLE packet size, jitter. Passive by default (subscribes only; macOS shares the BLE link
with mb/xiao_cam.py, so the valence stream keeps running). --kick writes 0xFF to start the stream
if nothing else has. Writes plan/xiao-probe.json for the dog panel.

  flybrain/.venv/bin/python mb/xiao_probe.py [--secs 15] [--kick]
"""
import argparse, asyncio, io, json, statistics as st, time
from pathlib import Path
from bleak import BleakClient, BleakScanner
from PIL import Image

CAM, CTRL = "19b10001-e8f2-537e-4f6c-d104768a1214", "19b10003-e8f2-537e-4f6c-d104768a1214"
OUT = Path(__file__).resolve().parent.parent / "plan" / "xiao-probe.json"
a = argparse.ArgumentParser(); a.add_argument("--secs", type=float, default=15); a.add_argument("--kick", action="store_true")
o = a.parse_args()


async def main():
    d = await BleakScanner.find_device_by_name("XIAO-Sense", timeout=10)
    if not d:
        # already connected elsewhere on this Mac: not advertising, so look it up among connected peripherals
        devs = await BleakScanner.discover(timeout=5, service_uuids=["19b10000-e8f2-537e-4f6c-d104768a1214"])
        d = devs[0] if devs else None
    if not d:
        print("XIAO-Sense not found (powered? advertising?)"); return
    pk, frames, buf, sizes = [], [], [], set()
    t_first = None

    def on(_, b):
        nonlocal t_first
        b, t = bytes(b), time.time()
        t_first = t_first or t
        pk.append((t, len(b))); sizes.add(len(b))
        if b[0] == 1: buf.clear()
        elif b[0] == 2: buf.append(b[4:])
        elif b[0] == 3 and buf:
            frames.append((t, b"".join(buf))); buf.clear()

    async with BleakClient(d) as c:
        mtu = getattr(c, "mtu_size", None)
        await c.start_notify(CAM, on)
        if o.kick: await c.write_gatt_char(CTRL, b"\xff", response=True)
        await asyncio.sleep(o.secs)
        await c.stop_notify(CAM)
    if not frames:
        print(f"no frames in {o.secs}s ({len(pk)} packets) — nothing started the stream; retry with --kick"); return
    span = frames[-1][0] - frames[0][0] or 1
    fb = [len(j) for _, j in frames]
    gaps = [(frames[i][0] - frames[i - 1][0]) * 1000 for i in range(1, len(frames))]
    res = Image.open(io.BytesIO(frames[-1][1])).size
    Image.open(io.BytesIO(frames[-1][1])).save(OUT.with_suffix(".jpg"))
    air = sum(n for _, n in pk) / ((pk[-1][0] - pk[0][0]) or 1)
    r = {"at": time.strftime("%H:%M:%S"), "secs": o.secs, "transport": "Bluetooth LE GATT notifications",
         "mtu": mtu, "packet_bytes_max": max(sizes), "packets": len(pk), "packets_per_s": round(len(pk) / span, 1),
         "frames": len(frames), "fps": round((len(frames) - 1) / span, 2), "resolution": f"{res[0]}x{res[1]}",
         "jpeg_bytes_avg": round(st.mean(fb)), "jpeg_bytes_min": min(fb), "jpeg_bytes_max": max(fb),
         "payload_kbps": round(sum(fb[1:]) * 8 / span / 1000, 1), "air_kbps": round(air * 8 / 1000, 1),
         "gap_ms_median": round(st.median(gaps), 1) if gaps else None, "gap_ms_p95": round(sorted(gaps)[int(len(gaps) * .95) - 1], 1) if gaps else None}
    OUT.write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))

asyncio.run(main())
