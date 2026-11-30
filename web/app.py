# -*- coding: utf-8 -*-
"""web/app.py —— 采样主流程的本地网页界面（零第三方依赖，只用标准库）

启动：
    cd D:\\vscodeProject\\crm
    $env:LLM_API_KEY = "sk-..."        # 也可以直接在网页里填
    python web\\app.py                 # 然后浏览器打开 http://127.0.0.1:8765

它做三件事：
  1. 把 sample_loop.py 的参数做成表单
  2. 用子进程跑主流程，实时把日志回传到网页
  3. 跑完解析 rounds_summary.json / best_zone_spec.json / best_samples.csv 并画图

只监听 127.0.0.1，密钥不落盘（只传给子进程的环境变量）。
"""
import csv
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
HOST, PORT = "127.0.0.1", 8765

JOB = {"proc": None, "lines": [], "status": "idle", "out": "", "cmd": "",
       "t0": None, "rc": None}
LOCK = threading.Lock()


# ---------------------------------------------------------------- 子进程
def start_job(params: dict) -> dict:
    with LOCK:
        if JOB["proc"] and JOB["proc"].poll() is None:
            return {"ok": False, "error": "已有任务在跑，先停止或等它结束"}

    n = int(params.get("n") or 150)
    rounds = int(params.get("rounds") or 3)
    model = (params.get("model") or "").strip() or None
    dvol = params.get("domain_vol")
    out = (params.get("out") or "").strip()
    if not out:
        out = os.path.join("out", "web_" + time.strftime("%m%d_%H%M%S"))
    if os.path.isabs(out):
        out = os.path.relpath(out, ROOT)

    cmd = [PY, "-u", os.path.join("rag", "sample_loop.py"),
           "--rounds", str(rounds), "--n", str(n), "--out", out]
    if model:
        cmd += ["--model", model]
    if dvol not in (None, "", ):
        try:
            cmd += ["--domain-vol", str(float(dvol))]
        except ValueError:
            pass

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    key = (params.get("api_key") or "").strip()
    if key:
        env["LLM_API_KEY"] = key
    prov = (params.get("provider") or "").strip()
    if prov:
        env["LLM_PROVIDER"] = prov

    with LOCK:
        JOB.update({"lines": [], "status": "running", "out": out,
                    "cmd": " ".join(cmd), "t0": time.time(), "rc": None})
    try:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                bufsize=1)
    except Exception as e:
        with LOCK:
            JOB.update({"status": "error", "lines": [f"[启动失败] {e}"]})
        return {"ok": False, "error": str(e)}

    with LOCK:
        JOB["proc"] = proc

    def _reader():
        for raw in iter(proc.stdout.readline, b""):
            txt = raw.decode("utf-8", "replace").rstrip()
            with LOCK:
                JOB["lines"].append(txt)
        proc.wait()
        with LOCK:
            JOB["rc"] = proc.returncode
            JOB["status"] = "done" if proc.returncode == 0 else "error"
            JOB["lines"].append(f"[进程结束] 退出码 {proc.returncode}"
                                f"，用时 {time.time() - (JOB['t0'] or time.time()):.1f}s")

    threading.Thread(target=_reader, daemon=True).start()
    return {"ok": True, "out": out, "cmd": " ".join(cmd)}


def stop_job() -> dict:
    with LOCK:
        p = JOB["proc"]
    if p and p.poll() is None:
        p.terminate()
        return {"ok": True}
    return {"ok": False, "error": "没有在跑的任务"}


# ---------------------------------------------------------------- 结果解析
def _read_json(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return None


def load_result() -> dict:
    with LOCK:
        out, status = JOB["out"], JOB["status"]
    if not out:
        return {"ok": False, "error": "还没有跑过任务"}
    base = os.path.join(ROOT, out)
    res = {"ok": True, "out": out, "status": status}

    summary = _read_json(os.path.join(base, "rounds_summary.json"))
    if summary:
        rows = []
        for h in summary.get("rounds") or []:
            meta = h.get("_meta") or {}
            rows.append({
                "round": h.get("round"),
                "weights": h.get("weights"),
                "pool": meta.get("pool_size"),
                "n_final": meta.get("n_final"),
                "eff": h.get("eff"),
                "gain": h.get("eff_gain"),
                "volume": ((h.get("volume") or {}).get("GOOD") or {}).get("after"),
                "domain_volume": h.get("domain_volume"),
                "pass": h.get("pass_samples"),
                "fail": h.get("fail_samples"),
                "fail_rate": h.get("fail_rate"),
                "source": h.get("source"),
            })
        res["rounds"] = rows
        res["elapsed"] = summary.get("elapsed_s")
        res["stopped_early"] = summary.get("stopped_early")
        res["stop_reason"] = summary.get("stop_reason")

    spec = _read_json(os.path.join(base, "best_zone_spec.json"))
    if spec:
        res["spec"] = {"summary": spec.get("summary"),
                       "domain": (spec.get("domain") or {}).get("bounds"),
                       "domain_volume": (spec.get("domain") or {}).get("volume"),
                       "zones": spec.get("zones")}

    csv_path = os.path.join(base, "best_samples.csv")
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        res["samples"] = rows[:200]
        res["n_samples"] = len(rows)
    return res


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "SamplingUI/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code, body=b"", ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/api/log":
                q = parse_qs(u.query)
                since = int((q.get("since") or ["0"])[0])
                with LOCK:
                    lines = JOB["lines"][since:]
                    status = JOB["status"]
                    out = JOB["out"]
                    cmd = JOB["cmd"]
                    t0 = JOB["t0"]
                self._json({"lines": lines, "next": since + len(lines),
                            "status": status, "out": out, "cmd": cmd,
                            "elapsed": round(time.time() - t0, 1) if t0 else 0})
            elif u.path == "/api/result":
                self._json(load_result())
            elif u.path == "/api/state":
                with LOCK:
                    self._json({"status": JOB["status"], "out": JOB["out"]})
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
        except Exception:
            traceback.print_exc()
            self._send(500, b"server error", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            params = json.loads(raw or b"{}")
        except Exception:
            params = {}
        try:
            if u.path == "/api/run":
                self._json(start_job(params))
            elif u.path == "/api/stop":
                self._json(stop_job())
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
        except Exception:
            traceback.print_exc()
            self._json({"ok": False, "error": "server error"}, 500)


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>采样主流程 · 控制台</title>
<style>
  :root{--bg:#0f1115;--panel:#171a21;--line:#262b36;--fg:#e6e9ef;--dim:#9aa4b2;
        --acc:#4f8cff;--ok:#3fbf7f;--warn:#f0b429;--bad:#ff6b6b;--good:#4f8cff;
        --risk:#f0b429;--fill:#3fbf7f}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
       font:13px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
  header{padding:14px 18px;border-bottom:1px solid var(--line);
         display:flex;align-items:center;gap:14px}
  header h1{font-size:15px;margin:0;font-weight:600;letter-spacing:.5px}
  .pill{padding:2px 9px;border-radius:20px;font-size:12px;border:1px solid var(--line)}
  .pill.idle{color:var(--dim)} .pill.running{color:var(--acc);border-color:var(--acc)}
  .pill.done{color:var(--ok);border-color:var(--ok)}
  .pill.error{color:var(--bad);border-color:var(--bad)}
  main{display:grid;grid-template-columns:300px 1fr 420px;gap:14px;padding:14px;
       height:calc(100vh - 52px)}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;
         padding:12px;overflow:auto}
  h2{font-size:12px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px;
     margin:0 0 10px}
  label{display:block;font-size:12px;color:var(--dim);margin:10px 0 4px}
  input,select{width:100%;background:#0d1015;border:1px solid var(--line);
               color:var(--fg);border-radius:7px;padding:7px 9px;font-size:13px}
  input:focus,select:focus{outline:none;border-color:var(--acc)}
  .row{display:flex;gap:8px}
  .row>*{flex:1}
  button{width:100%;margin-top:12px;padding:9px;border-radius:8px;border:0;
         background:var(--acc);color:#fff;font-size:13px;font-weight:600;cursor:pointer}
  button:hover{filter:brightness(1.1)}
  button.ghost{background:transparent;border:1px solid var(--line);color:var(--dim)}
  button:disabled{opacity:.45;cursor:not-allowed}
  pre{margin:0;white-space:pre-wrap;word-break:break-all;font:12px/1.55 Consolas,monospace;
      color:#c8d0dc}
  #log{height:100%;overflow:auto}
  .tbl{width:100%;border-collapse:collapse;font-size:12px}
  .tbl th,.tbl td{padding:5px 6px;border-bottom:1px solid var(--line);text-align:right}
  .tbl th{color:var(--dim);font-weight:500}
  .tbl td:first-child,.tbl th:first-child{text-align:left}
  .best{color:var(--ok);font-weight:600}
  .warn{color:var(--warn)} .bad{color:var(--bad)}
  .zonecard{border:1px solid var(--line);border-radius:8px;padding:8px;margin-bottom:8px}
  .zonecard b{font-size:12px}
  .muted{color:var(--dim)}
  .kv{display:flex;justify-content:space-between;padding:3px 0;font-size:12px}
  canvas{width:100%;height:240px;background:#0d1015;border-radius:8px}
  .legend{display:flex;gap:12px;font-size:12px;color:var(--dim);margin:6px 0}
  .dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px}
</style>
</head>
<body>
<header>
  <h1>采样主流程 · 控制台</h1>
  <span id="state" class="pill idle">空闲</span>
  <span id="elapsed" class="muted"></span>
  <span id="outdir" class="muted" style="margin-left:auto"></span>
</header>

<main>
  <div class="panel">
    <h2>参数</h2>
    <label>目标样本数 n</label>
    <input id="n" type="number" value="150" min="10" step="10">
    <label>最大轮数 rounds</label>
    <input id="rounds" type="number" value="3" min="1" max="8">
    <label>模型</label>
    <select id="model">
      <option value="deepseek-chat" selected>deepseek-chat（快）</option>
      <option value="deepseek-flash">deepseek-flash</option>
      <option value="deepseek-v4-pro">deepseek-v4-pro（最强，慢）</option>
      <option value="">跟随配置</option>
    </select>
    <label>域体积（留空=3%）</label>
    <input id="domain_vol" type="text" placeholder="0.03">
    <label>输出目录（留空=自动命名）</label>
    <input id="out" type="text" placeholder="out\web_xxxx">
    <label>API Key（可选，仅本次进程用）</label>
    <input id="api_key" type="password" placeholder="留空则用环境变量 LLM_API_KEY">
    <button id="btnRun">开始采样</button>
    <button id="btnStop" class="ghost">停止</button>
    <div class="muted" style="margin-top:14px;font-size:11px">
      一次 150 样本 × 3 轮约 15 秒。<br>
      每次运行写独立目录，不会覆盖旧结果。
    </div>
  </div>

  <div class="panel">
    <h2>运行日志</h2>
    <div id="log"><pre id="logtext"></pre></div>
  </div>

  <div class="panel">
    <h2>结果</h2>
    <div id="result" class="muted">跑完这里会出汇总表、三区规格和散点图。</div>
  </div>
</main>

<script>
let since = 0, timer = null;

const $ = id => document.getElementById(id);
const fmt = v => (v === null || v === undefined) ? "—" : (typeof v === "number" ? (Math.abs(v) < 1 && v !== 0 ? v.toFixed(3) : v.toFixed(1)) : v);

function setState(s){
  const el = $("state");
  el.className = "pill " + s;
  el.textContent = ({idle:"空闲", running:"运行中", done:"完成", error:"失败"})[s] || s;
  $("btnRun").disabled = (s === "running");
}

async function pollLog(){
  try{
    const r = await fetch("/api/log?since=" + since);
    const d = await r.json();
    if(d.lines && d.lines.length){
      const t = $("logtext");
      const atBottom = t.parentElement.scrollTop + t.parentElement.clientHeight >= t.parentElement.scrollHeight - 30;
      t.textContent += d.lines.join("\n") + "\n";
      since = d.next;
      if(atBottom) t.parentElement.scrollTop = t.parentElement.scrollHeight;
    }
    setState(d.status);
    $("elapsed").textContent = d.status === "running" ? d.elapsed.toFixed(1) + " s" : "";
    $("outdir").textContent = d.out ? "输出：" + d.out : "";
    if(d.status === "done" || d.status === "error"){
      clearInterval(timer); timer = null;
      await loadResult();
    }
  }catch(e){ /* 忽略瞬时错误 */ }
}

function startPolling(){
  if(timer) clearInterval(timer);
  timer = setInterval(pollLog, 500);
  pollLog();
}

$("btnRun").onclick = async () => {
  $("logtext").textContent = ""; since = 0;
  setState("running");
  const body = {
    n: $("n").value, rounds: $("rounds").value, model: $("model").value,
    domain_vol: $("domain_vol").value, out: $("out").value,
    api_key: $("api_key").value
  };
  const r = await fetch("/api/run", {method:"POST", headers:{"Content-Type":"application/json"},
                                     body: JSON.stringify(body)});
  const d = await r.json();
  if(!d.ok){ alert(d.error || "启动失败"); setState("idle"); return; }
  startPolling();
};

$("btnStop").onclick = async () => {
  await fetch("/api/stop", {method:"POST"});
};

function tableHTML(rows){
  let h = "<table class='tbl'><tr><th>轮</th><th>池</th><th>需撒</th><th>改善</th>" +
          "<th>域体积</th><th>合格</th><th>失败</th></tr>";
  let best = Math.min(...rows.map(r=>r.eff).filter(v=>v!=null));
  rows.forEach(r=>{
    const cls = (r.eff === best) ? "best" : "";
    h += `<tr><td>${r.round}</td><td>${fmt(r.pool)}</td><td class="${cls}">${r.eff?r.eff.toFixed(2):"—"}</td>` +
         `<td>${r.gain==null?"—":(r.gain>0?"+":"")+(100*r.gain).toFixed(1)+"%"}</td>` +
         `<td>${r.domain_volume? (100*r.domain_volume).toFixed(2)+"%" : "—"}</td>` +
         `<td>${fmt(r.pass)}</td><td class="${(r.fail||0)>0?"warn":""}">${fmt(r.fail)}</td></tr>`;
  });
  return h + "</table>";
}

function zonesHTML(spec){
  if(!spec || !spec.zones) return "";
  const colors = {GOOD:"var(--good)", RISK:"var(--risk)", FILL:"var(--fill)"};
  return spec.zones.map(z=>{
    const ranges = Object.entries(z.ranges||{}).map(([k,v])=>`${k}∈[${v[0]},${v[1]}]`).join(" ∧ ") || "无谓词（域内兜底）";
    return `<div class="zonecard"><b style="color:${colors[z.name]||"#fff"}">${z.name}</b>
      <span class="muted">权重 ${z.weight}</span>
      <div class="muted" style="font-size:12px;margin-top:4px">${ranges}</div></div>`;
  }).join("");
}

const DIMS = ["L","D","wheelbase","a_ratio","c_ratio","n","arm_t","arm_w"];
let samples = [];

function scatter(xKey, yKey){
  const cv = $("scatter");
  if(!cv || !samples.length) return;
  const ctx = cv.getContext("2d");
  const W = cv.width = cv.clientWidth * devicePixelRatio;
  const H = cv.height = cv.clientHeight * devicePixelRatio;
  const pad = 28 * devicePixelRatio;
  ctx.clearRect(0,0,W,H);
  const xs = samples.map(s=>+s[xKey]), ys = samples.map(s=>+s[yKey]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const px = v => pad + (v - x0) / ((x1 - x0) || 1) * (W - 2*pad);
  const py = v => H - pad - (v - y0) / ((y1 - y0) || 1) * (H - 2*pad);
  ctx.strokeStyle = "#262b36"; ctx.lineWidth = 1;
  ctx.strokeRect(pad, pad, W-2*pad, H-2*pad);
  const colors = {GOOD:"#4f8cff", RISK:"#f0b429", FILL:"#3fbf7f", ALL:"#9aa4b2"};
  samples.forEach(s=>{
    ctx.fillStyle = colors[s.zone] || "#9aa4b2";
    ctx.beginPath(); ctx.arc(px(+s[xKey]), py(+s[yKey]), 2.6*devicePixelRatio, 0, 6.284); ctx.fill();
  });
  ctx.fillStyle = "#9aa4b2"; ctx.font = (11*devicePixelRatio)+"px sans-serif";
  ctx.fillText(`${xKey} →`, W-pad-38*devicePixelRatio, H-8*devicePixelRatio);
  ctx.fillText(`↑ ${yKey}`, 6*devicePixelRatio, 16*devicePixelRatio);
  ctx.fillText(x0.toFixed(2), pad, H-pad+14*devicePixelRatio);
  ctx.fillText(x1.toFixed(2), W-pad-30*devicePixelRatio, H-pad+14*devicePixelRatio);
}

async function loadResult(){
  const r = await fetch("/api/result");
  const d = await r.json();
  if(!d.ok){ return; }
  let h = "";
  if(d.rounds && d.rounds.length){
    const best = d.rounds.reduce((a,b)=> (b.eff < a.eff ? b : a));
    h += `<div class="kv"><span class="muted">最优轮</span><b>第 ${best.round} 轮 · 需撒 ${best.eff}</b></div>`;
    if(d.elapsed) h += `<div class="kv"><span class="muted">总耗时</span><span>${d.elapsed}s</span></div>`;
    h += tableHTML(d.rounds);
  }
  if(d.spec){
    h += `<h2 style="margin-top:14px">最优轮规格</h2>`;
    h += `<div class="muted" style="font-size:12px;margin-bottom:8px">${d.spec.summary||""}</div>`;
    h += `<div class="kv"><span class="muted">域体积</span><span>${d.spec.domain_volume?(100*d.spec.domain_volume).toFixed(2)+"%":"—"}</span></div>`;
    h += zonesHTML(d.spec);
  }
  if(d.samples && d.samples.length){
    samples = d.samples;
    h += `<h2 style="margin-top:14px">样本分布（${d.n_samples} 个）</h2>
      <div class="row" style="margin-bottom:8px">
        <select id="xk">${DIMS.map(k=>`<option ${k==="L"?"selected":""}>${k}</option>`).join("")}</select>
        <select id="yk">${DIMS.map(k=>`<option ${k==="D"?"selected":""}>${k}</option>`).join("")}</select>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:var(--good)"></i>GOOD</span>
        <span><i class="dot" style="background:var(--risk)"></i>RISK</span>
        <span><i class="dot" style="background:var(--fill)"></i>FILL</span>
      </div>
      <canvas id="scatter"></canvas>`;
    $("result").innerHTML = h;
    const draw = () => scatter($("xk").value, $("yk").value);
    $("xk").onchange = draw; $("yk").onchange = draw;
    draw();
  } else {
    $("result").innerHTML = h;
  }
}

// 页面打开时若已有跑完的结果，直接展示
fetch("/api/state").then(r=>r.json()).then(d=>{
  setState(d.status || "idle");
  if(d.status !== "idle"){ startPolling(); }
  if(d.status === "done" || d.status === "error") loadResult();
});
</script>
</body>
</html>
"""


def main():
    if not os.path.exists(os.path.join(ROOT, "rag", "sample_loop.py")):
        print(f"[错误] 找不到 {ROOT}\\rag\\sample_loop.py，脚本要放在项目的 web\\ 目录下")
        return 1
    has_key = bool(os.environ.get("LLM_API_KEY"))
    print(f"项目目录：{ROOT}")
    print(f"Python  ：{PY}")
    print(f"API key ：{'环境变量已设置' if has_key else '未设置（可在网页里填）'}")
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"\n打开浏览器访问： http://{HOST}:{PORT}\n（Ctrl+C 停止）\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
