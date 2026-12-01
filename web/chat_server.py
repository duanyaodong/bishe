# -*- coding: utf-8 -*-
"""chat_server.py —— 把 chat_agent 包成网页聊天窗口（零第三方依赖）

启动：
  .venv\\Scripts\\python.exe web\\chat_server.py --port 8771
浏览器打开 http://127.0.0.1:8771/

接口：
  GET  /              聊天页面
  POST /api/turn      {"text": "..."} → {"reply": "..."}
  POST /api/reset     → {"reply": "..."}
  GET  /api/state     当前参数与上批结果
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import chat_agent  # noqa: E402

AGENT = None
LOCK = threading.Lock()

PAGE = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>穿越机设计助手</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:"Microsoft YaHei",system-ui,sans-serif;background:#f3f4f6;color:#111827}
.app{max-width:920px;height:100vh;margin:0 auto;display:flex;flex-direction:column;background:#fff;
  box-shadow:0 0 40px rgba(0,0,0,.06)}
header{padding:14px 20px;border-bottom:1px solid #e5e7eb;display:flex;justify-content:space-between;align-items:center}
header b{font-size:15px} header span{font-size:12px;color:#6b7280}
#log{flex:1;overflow-y:auto;padding:18px 20px;display:flex;flex-direction:column;gap:12px}
.msg{max-width:78%;padding:10px 13px;border-radius:12px;font-size:14px;line-height:1.65;white-space:pre-wrap;word-break:break-word}
.me{align-self:flex-end;background:#2563eb;color:#fff;border-bottom-right-radius:4px}
.bot{align-self:flex-start;background:#f3f4f6;border:1px solid #e5e7eb;border-bottom-left-radius:4px;font-family:inherit}
.bot.mono{font-family:Consolas,monospace;font-size:12.5px}
footer{border-top:1px solid #e5e7eb;padding:12px 16px;display:flex;gap:10px;align-items:flex-end}
textarea{flex:1;height:46px;max-height:140px;resize:none;border:1px solid #d1d5db;border-radius:10px;
  padding:11px 12px;font-family:inherit;font-size:14px;outline:none}
textarea:focus{border-color:#2563eb;box-shadow:0 0 0 3px rgba(37,99,235,.12)}
button{background:#2563eb;color:#fff;border:0;border-radius:10px;padding:11px 18px;font-size:14px;cursor:pointer}
button:disabled{background:#9ca3af}
.tip{padding:10px 20px 0;font-size:12px;color:#6b7280}
.tip a{color:#2563eb;cursor:pointer;margin-right:10px}
</style></head><body>
<div class="app">
  <header><div><b>穿越机设计助手</b><div style="font-size:12px;color:#6b7280">采样 · 建模 · 多目标优化，都在这里</div></div>
    <span id="st"></span></header>
  <div class="tip" id="tips"></div>
  <div id="log"></div>
  <footer>
    <textarea id="inp" placeholder="说人话就行，例如：轴距 250，臂厚 6，臂宽不超过 20，采 150 个"></textarea>
    <button id="send">发送</button>
  </footer>
</div>
<script>
const $=id=>document.getElementById(id);
const log=$('log');
function add(who,text,mono){
  const d=document.createElement('div');
  d.className='msg '+(who==='me'?'me':'bot')+(mono?' mono':'');
  d.textContent=text; log.appendChild(d); log.scrollTop=log.scrollHeight; return d;
}
async function turn(text){
  add('me',text);
  const d=add('bot','思考中…');
  try{
    const r=await fetch('/api/turn',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text})});
    const j=await r.json();
    d.textContent=j.reply||j.error||'（无响应）';
  }catch(e){d.textContent='请求失败：'+e;}
  log.scrollTop=log.scrollHeight;
}
$('send').onclick=async()=>{const v=$('inp').value.trim(); if(!v)return; $('inp').value=''; await turn(v);};
$('inp').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();$('send').click();}});
fetch('/api/tips').then(r=>r.json()).then(d=>{
  d.examples.forEach(t=>{const a=document.createElement('a');a.textContent='「'+t+'」';
    a.onclick=()=>{$('inp').value=t;$('inp').focus();};$('tips').appendChild(a);});
});
// URL 预填：/#消息1|消息2 —— 依次自动发送（演示/截图用）
(async()=>{const raw=decodeURIComponent((location.hash||'').slice(1));
  if(!raw)return; for(const part of raw.split('|')){ if(part.trim()){await turn(part.trim());
  await new Promise(r=>setTimeout(r,150));} }})();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path.startswith("/api/tips"):
            self._json({"examples": [
                "能给哪些参数？",
                "轴距 250，臂厚 6，臂宽不超过 20，采 150 个",
                "前段 0.6，尾段 0.3",
                "L=300，D=60，轴距 250，臂厚 12，建个模型",
                "把上一批样本建 5 个",
                "做多目标优化"]})
        elif self.path.startswith("/api/state"):
            self._json({"state": AGENT.state, "n": AGENT.n,
                        "last": (AGENT.last or {}).get("samples")})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            payload = {}
        if self.path.startswith("/api/turn"):
            text = str(payload.get("text") or "")
            with LOCK:
                reply = AGENT.turn(text)
            if reply == "__QUIT__":
                reply = "（已退出对话）"
            self._json({"reply": reply})
        elif self.path.startswith("/api/reset"):
            with LOCK:
                AGENT.state = {"fixed": {}, "ranges": {}}
                AGENT.last = None
            self._json({"reply": "已清空参数。"})
        else:
            self._json({"error": "not found"}, 404)


def main(argv=None) -> int:
    global AGENT
    ap = argparse.ArgumentParser(description="网页聊天窗口（采样/建模/优化）")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="out/chat")
    ap.add_argument("--tool-calling", action="store_true",
                    help="智能体模式：LLM 自己决定调用哪个工具")
    a = ap.parse_args(argv)
    AGENT = chat_agent.Agent(no_llm=a.no_llm, out_root=a.out, model=a.model,
                             tool_calling=a.tool_calling)
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"[chat] http://{a.host}:{a.port}  （Ctrl+C 退出）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
