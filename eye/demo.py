"""demo.py — live FlyEye: browser webcam -> 24x24 fly-eye columns -> connectome optic lobe -> "ESCAPE!".

    python demo.py [tag=flyeye-s0] [--port 8810]

The page at http://127.0.0.1:<port>/ uses the browser's camera (getUserMedia — the browser asks once),
shrinks each frame to the fly's 24x24 column grid and POSTs it here; this process runs the connectome
network one frame at a time (FlyEyeStream) and answers with the threat. Every frame also writes
out/escape.json = {"t": unix_ts, "threat": float, "dir": "LEFT|AHEAD|RIGHT", "escape": bool}
for the robot bridge (owned by the FIREFLY main session).
"""
import json, pathlib, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from flyeye import FlyEye, FlyEyeStream

HERE = pathlib.Path(__file__).parent
args = sys.argv[1:]
TAG = next((a for a in args if not a.startswith("--") and not a.isdigit()), "flyeye-s0")
PORT = int(args[args.index("--port") + 1]) if "--port" in args else 8810
THRESH = 0.6
torch.set_num_threads(4)

m = FlyEye(rewire_seed=(1000 + int(TAG.split("-s")[1].split("-")[0])) if TAG.startswith("rewired") else None)
m.load_state_dict(torch.load(HERE / "out" / "runs" / f"{TAG}.pt", map_location="cpu"))
ESC = HERE / "out" / "escape.json"
st = {"stream": FlyEyeStream(m), "lum": None, "hold": 0, "dir": "", "lock": threading.Lock()}


def step(eye: np.ndarray) -> dict:
    with st["lock"]:
        mu = float(eye.mean())                                   # slow gain control (photoreceptor adaptation)
        st["lum"] = mu if st["lum"] is None else 0.97 * st["lum"] + 0.03 * mu
        eye = np.clip(eye * (0.6 / max(st["lum"], 1e-3)), 0, 1).astype(np.float32)
        t1 = time.perf_counter()
        p, act = st["stream"].step(eye)
        ms = (time.perf_counter() - t1) * 1000
        threat = 0.0 if p is None else float(1 - p[0])
        d = "" if p is None else ["LEFT", "AHEAD", "RIGHT"][int(np.argmax(p[1:]))]
        if threat > THRESH:
            st["hold"], st["dir"] = 10, d
        st["hold"] = max(0, st["hold"] - 1)
        esc = st["hold"] > 0
        out = {"t": time.time(), "threat": threat, "dir": st["dir"] if esc else d, "escape": esc}
        ESC.write_text(json.dumps(out))
        a = act / (act.max() + 1e-6)
        st["last"] = out
        out.update(p=None if p is None else [float(x) for x in p], ms=ms, model=TAG,
                   act=(a * 255).astype(np.uint8).flatten().tolist(), eye=(eye * 255).astype(np.uint8).flatten().tolist())
        st["last"] = dict(out, src=st.get("src", "browser"))
        return out


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>FlyEye live</title>
<style>body{margin:0;background:#0b0b12;color:#e8e8f0;font:16px system-ui;display:flex;flex-direction:column;height:100vh}
#ban{padding:14px 20px;font:700 26px system-ui;background:#16161f;transition:background .1s}#ban.esc{background:#d4283a}
#row{display:flex;gap:12px;padding:12px;flex-wrap:wrap}.c{display:flex;flex-direction:column;gap:6px;align-items:center}
.c span{font-size:13px;color:#9a9ab0}video,canvas{width:300px;height:300px;border-radius:10px;background:#000;image-rendering:pixelated;object-fit:cover}
#bars{width:300px}.b{margin:10px 0}.b i{display:block;height:18px;border-radius:4px;background:#3b82f6;width:0;transition:width .08s}.b.n i{background:#10b981}
#meta{color:#9a9ab0;font-size:13px;padding:0 20px}button{font:16px system-ui;padding:8px 14px;border-radius:8px;border:0;background:#7c5cff;color:#fff;cursor:pointer}</style></head>
<body><div id="ban">FlyEye — swoop your hand at the camera <select id="cam" style="font:15px system-ui;padding:6px;border-radius:8px"><option value="">default camera</option></select> <button id="go">Start camera</button></div>
<div id="row"><div class="c"><video id="v" autoplay playsinline muted></video><span>camera (mirrored)</span></div>
<div class="c"><canvas id="eye" width="24" height="24"></canvas><span>what the fly sees: 24×24 columns</span></div>
<div class="c"><canvas id="act" width="24" height="24"></canvas><span>optic-lobe output cells (T4/T5/Tm) — connectome wiring</span></div>
<div class="c" id="bars"></div></div><div id="meta"></div>
<script>
const C=["none","loom_left","loom_center","loom_right"];bars.innerHTML=C.map((c,i)=>`<div class="b ${i?'':'n'}">${c}<i id="b${i}"></i></div>`).join('');
const small=document.createElement('canvas');small.width=small.height=24;const sx=small.getContext('2d',{willReadFrequently:true});
function draw(cv,arr,heat){const x=cv.getContext('2d'),im=x.createImageData(24,24);for(let i=0;i<576;i++){const v=arr[i];
 if(heat){im.data[4*i]=Math.min(255,v*1.6);im.data[4*i+1]=Math.max(0,v*1.2-90);im.data[4*i+2]=Math.max(0,200-v*1.5)*(v>8?1:.3)}else{im.data[4*i]=im.data[4*i+1]=im.data[4*i+2]=v}im.data[4*i+3]=255}x.putImageData(im,0,0)}
let busy=false;
async function tick(){if(busy||!v.videoWidth)return;busy=true;const s=Math.min(v.videoWidth,v.videoHeight);
 sx.save();sx.translate(24,0);sx.scale(-1,1);sx.drawImage(v,(v.videoWidth-s)/2,(v.videoHeight-s)/2,s,s,0,0,24,24);sx.restore();
 const d=sx.getImageData(0,0,24,24).data,g=new Uint8Array(576);for(let i=0;i<576;i++)g[i]=(.299*d[4*i]+.587*d[4*i+1]+.114*d[4*i+2])|0;
 try{const r=await (await fetch('/frame',{method:'POST',body:g})).json();draw(eye,r.eye,false);draw(act,r.act,true);
  if(r.p)r.p.forEach((p,i)=>document.getElementById('b'+i).style.width=(p*100)+'%');
  ban.className=r.escape?'esc':'';ban.firstChild.textContent=r.escape?`ESCAPE!  threat ${r.dir}  (${r.threat.toFixed(2)})  `:`FlyEye — threat ${r.threat.toFixed(2)}  `;
  meta.textContent=`model ${r.model} · ${r.ms.toFixed(1)} ms/frame on CPU · 65 cell types · 605 connectome edges · ~20 fps`}catch(e){}
 busy=false}
let timer=null,xpoll=null;const XIAO='__xiao__';
async function xtick(){try{const r=await (await fetch('/state')).json();if(!r.eye)return;draw(eye,r.eye,false);draw(act,r.act,true);
 if(r.p)r.p.forEach((p,i)=>document.getElementById('b'+i).style.width=(p*100)+'%');
 ban.className=r.escape?'esc':'';ban.firstChild.textContent=r.escape?`ESCAPE!  threat ${r.dir}  (${r.threat.toFixed(2)})  `:`FlyEye — 🐶 dog camera · threat ${r.threat.toFixed(2)}  `;
 v.poster='';v.style.background='url(http://127.0.0.1:8811/xiao.jpg?'+Date.now()+') center/cover';
 meta.textContent=`model ${r.model} · XIAO ESP32-S3 over Bluetooth (mb/xiao_cam.py) · ${(Date.now()/1000-r.t).toFixed(1)} s old`}catch(e){}}
async function listCams(){const ds=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind=='videoinput');const cur=cam.value;
 cam.innerHTML=`<option value="${XIAO}">🐶 Dog camera (XIAO, Bluetooth)</option>`+ds.map((d,i)=>`<option value="${d.deviceId}">${d.label||'camera '+(i+1)}</option>`).join('');
 const want=cur||localStorage.flyCam;if(want&&ds.some(d=>d.deviceId==want))cam.value=want}
async function start(){if(v.srcObject)v.srcObject.getTracks().forEach(t=>t.stop());v.srcObject=null;
 if(cam.value==XIAO){localStorage.flyCam=XIAO;clearInterval(timer);timer=null;if(!xpoll)xpoll=setInterval(xtick,100);go.textContent='Restart camera';return}
 clearInterval(xpoll);xpoll=null;v.style.background='#000';
 const id=cam.value;v.srcObject=await navigator.mediaDevices.getUserMedia({video:id?{deviceId:{exact:id},width:640,height:480}:{width:640,height:480}});
 if(id)localStorage.flyCam=id;await listCams();go.textContent='Restart camera';if(!timer)timer=setInterval(tick,50)}
go.onclick=start;cam.onchange=()=>{if(v.srcObject)start()};listCams();
navigator.mediaDevices.addEventListener('devicechange',listCams);
if(new URLSearchParams(location.search).has('auto'))start().catch(()=>{});
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        buf = self.rfile.read(n)
        if self.path != "/frame" or n != 576:
            self.send_response(400); self.end_headers(); return
        eye = np.frombuffer(buf, np.uint8).reshape(24, 24).astype(np.float32) / 255
        body = json.dumps(step(eye)).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/state"):
            o = st.get("last") or {}
            a = {k: o[k] for k in ("t", "threat", "dir", "escape", "p", "model", "act", "eye") if k in o}
            body = json.dumps(a).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body); return
        if self.path.startswith("/reset"):
            st["stream"] = FlyEyeStream(m); st["lum"] = None
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE.encode())


if __name__ == "__main__":
    print(f"FlyEye live: http://127.0.0.1:{PORT}/  (model {TAG})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
