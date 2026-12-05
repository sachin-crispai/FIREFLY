"""xiao_cam — the dog's own camera: XIAO ESP32-S3 Sense ('XIAO-Sense', preloaded BLE camera firmware, OV3660)
→ 160x120 JPEG frames over Bluetooth → the valence brain (mb/live.py /frame) + preview (/xiao).
  flybrain/.venv/bin/python mb/xiao_cam.py [--url http://127.0.0.1:8811] [--rot 0|90|180|270]
Protocol (read off the wire, 2026-12-05): service 19b10000-…; write 0xFF to ctrl 19b10003 starts the stream;
cam 19b10001 notifies [01 id lenLo lenHi …] start · [02 id seq seq | JPEG bytes] data · [03 id …] end."""
import argparse, asyncio, io, time, urllib.request
import numpy as np
from PIL import Image
from bleak import BleakClient, BleakScanner

CAM, CTRL = "19b10001-e8f2-537e-4f6c-d104768a1214", "19b10003-e8f2-537e-4f6c-d104768a1214"
a = argparse.ArgumentParser(); a.add_argument("--url", default="http://127.0.0.1:8811"); a.add_argument("--rot", type=int, default=0)
a.add_argument("--flyeye", default="http://127.0.0.1:8810", help="also feed FlyEye (24x24 gray) — '' to skip")
o = a.parse_args()


def post(path, data, base=None):
    try: urllib.request.urlopen(urllib.request.Request((base or o.url) + path, data=data, method="POST"), timeout=2).read()
    except Exception as e: print("post", path, e)


def handle(jpg):
    try: im = Image.open(io.BytesIO(jpg)).convert("RGB")
    except Exception: return
    if o.rot: im = im.rotate(o.rot, expand=True)
    w, h = im.size; s = min(w, h)
    sq = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((64, 64))
    post("/frame", np.asarray(sq.convert("RGBA"), np.uint8).tobytes())
    if o.flyeye:   # FlyEye's page mirrors its webcam; do the same so LEFT/RIGHT match
        g = np.asarray(sq.convert("L").resize((24, 24)).transpose(Image.FLIP_LEFT_RIGHT), np.uint8)
        post("/frame", g.tobytes(), o.flyeye)
    b = io.BytesIO(); im.save(b, "JPEG", quality=85); post("/xiao", b.getvalue())


async def main():
    while True:
        d = await BleakScanner.find_device_by_name("XIAO-Sense", timeout=15)
        if not d:
            print("XIAO-Sense not found — is it powered?"); continue
        buf, n, t0 = [], 0, time.time()
        q = asyncio.Queue()
        def on(_, b):
            b = bytes(b)
            if b[0] == 1: buf.clear()
            elif b[0] == 2: buf.append(b[4:])
            elif b[0] == 3 and buf: q.put_nowait(b"".join(buf)); buf.clear()
        try:
            async with BleakClient(d) as c:
                await c.start_notify(CAM, on); await c.write_gatt_char(CTRL, b"\xff", response=True)
                print("streaming from", d.name)
                while c.is_connected:
                    try: jpg = await asyncio.wait_for(q.get(), 5)
                    except asyncio.TimeoutError:
                        await c.write_gatt_char(CTRL, b"\xff", response=True); continue
                    await asyncio.to_thread(handle, jpg); n += 1
                    if n % 50 == 0: print(f"{n} frames · {n / (time.time() - t0):.1f} fps")
        except Exception as e:
            print("ble:", e); await asyncio.sleep(2)

asyncio.run(main())
