# -*- coding: utf-8 -*-
"""nl_check.py —— 自然语言「定值自检」的网页实时反馈（零第三方依赖）

启动：
  .venv\\Scripts\\python.exe web\\nl_check.py --port 8770
然后浏览器打开 http://127.0.0.1:8770

接口：
  GET  /             页面
  POST /api/check    {"text": "...", "mode": "rule"|"llm"} → 13 条约束的红绿灯
  GET  /api/schema   变量表（供页面渲染输入提示）

原理：页面每 350ms 防抖把输入发到 /api/check（rule 模式走正则解析，不联网，毫秒级）；
点「用云端 LLM 重解析」才真正调模型（更准，2~5s）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "rag")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sample_from_nl as S  # noqa: E402

PAGE = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>穿越机参数自检 · 实时反馈</title>
<style>
:root{--ok:#1a7f37;--bad:#c62828;--warn:#8a6d3b;--muted:#6b7280;--bg:#f6f7f9;}
*{box-sizing:border-box}
body{margin:0;font-family:"Microsoft YaHei",system-ui,sans-serif;background:var(--bg);color:#1f2328}
.wrap{max-width:1180px;margin:0 auto;padding:22px 20px 40px}
h1{font-size:20px;margin:0 0 4px}
.sub{color:var(--muted);font-size:13px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:420px 1fr;gap:18px}
@media(max-width:900px){.grid{grid-template-columns:1fr}}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:14px 16px}
.card h2{font-size:13px;color:var(--muted);font-weight:600;margin:0 0 10px;letter-spacing:.3px}
textarea{width:100%;height:120px;resize:vertical;border:1px solid #d1d5db;border-radius:8px;
  padding:10px;font-family:inherit;font-size:14px;line-height:1.6;outline:none}
textarea:focus{border-color:#2563eb;box-shadow:0 0 0 3px rgba(37,99,235,.12)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{background:#eef2ff;color:#3730a3;border-radius:999px;padding:3px 9px;font-size:12px;cursor:pointer}
.chip:hover{background:#e0e7ff}
.row{display:flex;align-items:center;justify-content:space-between;margin-top:10px;gap:8px}
button{background:#2563eb;color:#fff;border:0;border-radius:8px;padding:8px 14px;font-size:13px;cursor:pointer}
button:disabled{background:#9ca3af;cursor:default}
.badge{display:inline-flex;align-items:center;gap:6px;font-size:14px;font-weight:600;
  padding:6px 12px;border-radius:999px}
.b-ok{background:#e6f4ea;color:var(--ok)} .b-bad{background:#fdecec;color:var(--bad)}
.b-idle{background:#eef0f3;color:var(--muted)}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block}
.d-ok{background:var(--ok)} .d-bad{background:var(--bad)} .d-unk{background:#9ca3af}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid #f0f1f3;vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px}
.mono{font-family:Consolas,monospace;font-size:12px;color:#374151}
.tag{font-size:11px;color:#6b7280}
.pill{font-size:11px;padding:2px 7px;border-radius:999px;white-space:nowrap}
.p-ok{background:#e6f4ea;color:var(--ok)} .p-bad{background:#fdecec;color:var(--bad)}
.p-unk{background:#eef0f3;color:#555}
.msg{margin-top:12px;padding:10px 12px;border-left:3px solid var(--bad);background:#fff5f5;
  border-radius:6px;font-size:13px;white-space:pre-wrap;display:none}
.msg.ok{border-color:var(--ok);background:#f3faf5}
.note{margin-top:8px;font-size:12px;color:var(--warn);white-space:pre-wrap}
.parsed{margin-top:12px;font-size:12px;color:#374151;line-height:1.9}
.parsed b{color:#111}
.err{color:var(--bad);font-size:12px;margin-top:6px}
</style></head><body>
<div class="wrap">
  <h1>穿越机参数自检 · 实时反馈</h1>
  <div class="sub">输入设计参数（可夹带自然语言）。只看<b>你给的这些数本身</b>是否互相矛盾——越界不作为判错依据。</div>
  <div class="grid">
    <div>
      <div class="card">
        <h2>输入</h2>
        <textarea id="inp" placeholder="例如：前段长度比例系数 0.6，尾段 0.3&#10;或：轴距 250，臂厚 6，臂宽不超过 20"></textarea>
        <div class="chips" id="chips"></div>
        <div class="row">
          <span class="badge b-idle" id="badge"><span class="dot d-unk"></span>等待输入</span>
          <button id="llm">用云端 LLM 重解析</button>
        </div>
        <div class="err" id="err"></div>
        <div class="parsed" id="parsed"></div>
        <div class="note" id="note"></div>
      </div>
    </div>
    <div class="card">
      <h2>13 条几何约束</h2>
      <table><thead><tr><th style="width:26px"></th><th>约束</th><th>代入结果</th><th style="width:92px">状态</th></tr></thead>
      <tbody id="tb"><tr><td colspan="4" style="color:#9ca3af;padding:18px 8px">输入参数后实时显示…</td></tr></tbody></table>
      <div class="msg" id="msg"></div>
    </div>
  </div>
</div>
<script>
const $=id=>document.getElementById(id);
const ST={violated:["bad","违反"],satisfied:["ok","满足"],undecided:["unk","取决于其余"]};
let timer=null, seq=0;

fetch('/api/schema').then(r=>r.json()).then(d=>{
  const box=$('chips');
  d.chips.forEach(t=>{const s=document.createElement('span');s.className='chip';s.textContent=t;
    s.onclick=()=>{$('inp').value=t;$('inp').focus();run('rule');};box.appendChild(s);});
});

$('inp').addEventListener('input',()=>{clearTimeout(timer);timer=setTimeout(()=>run('rule'),350);});
$('llm').onclick=()=>run('llm');
// 支持 URL 预填：http://127.0.0.1:8770/#前段长度比例系数 0.6，尾段 0.3
(function(){const pre=decodeURIComponent((location.hash||'').slice(1));
  if(pre){$('inp').value=pre;run('rule');}})();

async function run(mode){
  const text=$('inp').value.trim(); const my=++seq;
  if(!text){render(null);return;}
  $('err').textContent=''; if(mode==='llm'){$('llm').disabled=true;$('llm').textContent='解析中…';}
  try{
    const r=await fetch('/api/check',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text,mode})});
    const d=await r.json();
    if(my!==seq)return;
    if(d.error){$('err').textContent=d.error;render(null);return;}
    render(d);
  }catch(e){$('err').textContent='请求失败：'+e;}
  finally{if(mode==='llm'){$('llm').disabled=false;$('llm').textContent='用云端 LLM 重解析';}}
}

function render(d){
  const tb=$('tb'),msg=$('msg'),badge=$('badge'),parsed=$('parsed'),note=$('note');
  if(!d){tb.innerHTML='<tr><td colspan="4" style="color:#9ca3af;padding:18px 8px">输入参数后实时显示…</td></tr>';
    badge.className='badge b-idle';badge.innerHTML='<span class="dot d-unk"></span>等待输入';
    msg.style.display='none';parsed.innerHTML='';note.textContent='';return;}
  const bad=d.items.filter(x=>x.status==='violated').length;
  badge.className='badge '+(bad?'b-bad':'b-ok');
  badge.innerHTML='<span class="dot '+(bad?'d-bad':'d-ok')+'"></span>'+
    (bad? bad+' 条约束被给定值违反' : '给定值之间无矛盾');
  tb.innerHTML=d.items.map(x=>{
    const [cls,label]=ST[x.status];
    return `<tr><td><span class="dot d-${cls}"></span></td>
      <td>${x.tag_cn}<div class="tag">${x.tag}</div></td>
      <td class="mono">${esc(x.expr||x.formula)}</td>
      <td><span class="pill p-${cls}">${label}</span></td></tr>`;}).join('');
  msg.style.display='block';msg.className='msg'+(bad?'':' ok');
  msg.textContent=d.message||'';
  const fx=Object.entries(d.parsed.fixed||{}).map(([k,v])=>`<b>${k}</b>=${v}`);
  const rg=Object.entries(d.parsed.ranges||{}).map(([k,v])=>`<b>${k}</b>∈[${v[0]}, ${v[1]}]`);
  parsed.innerHTML = (fx.length||rg.length)
    ? '识别到：'+fx.concat(rg).join('　')+(d.mode==='llm'?'　<span class="tag">（LLM）</span>':'')
    : '未识别到参数';
  note.textContent = (d.out_of_range||[]).length
    ? '提示（不判错）：'+d.out_of_range.map(b=>b.msg).join('；') : '';
}
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
</script></body></html>"""


def _schema():
    return {"chips": [
        "前段长度比例系数 0.6，尾段 0.3",
        "轴距 250，臂厚 6，臂宽不超过 20",
        "机身长 340，机身宽 45",
        "机身长 200，机身宽 100",
        "Ka=0.28, Kc=0.28",
        "arm_w=30",
        "L=250, arm_t=8, n 2.2~2.5",
    ], "vars": [{"key": k, "cn": S.CN[k], "bounds": list(S.BOUND[k])} for k in S.NAMES]}


def check(text: str, mode: str) -> dict:
    if mode == "llm":
        import llm_client as lc
        obj, how = S.parse_llm(text, None, lc)
        parsed = S.normalize_parsed(obj)
        parsed["source"] = how
    else:
        parsed = S.normalize_parsed(S.parse_rule_based(text))
        parsed["source"] = "rule"
    fixed, ranges = parsed["fixed"], parsed["ranges"]
    for k in list(ranges):
        if k in fixed:
            ranges.pop(k)
    direct = S.check_direct(fixed, ranges)
    oor = S.check_bounds(fixed, ranges)
    items = []
    for it in direct["items"]:
        row = {k: it[k] for k in ("id", "tag", "tag_cn", "status", "expr",
                                  "formula", "lhs", "rhs", "deps", "missing")}
        if it["status"] == "undecided":      # 未定：不展示角点上的任意取值，只给公式
            row["expr"] = it["formula"]
        items.append(row)
    msg = S._direct_message(direct, fixed).replace("**", "")
    return {"mode": mode, "parsed": {"fixed": fixed, "ranges": ranges},
            "verdict": direct["verdict"], "items": items,
            "out_of_range": oor, "message": msg}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/schema"):
            self._send(200, json.dumps(_schema(), ensure_ascii=False).encode())
        elif self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if not self.path.startswith("/api/check"):
            self._send(404, b'{"error":"not found"}')
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
            out = check(str(payload.get("text") or ""), str(payload.get("mode") or "rule"))
            self._send(200, json.dumps(out, ensure_ascii=False).encode())
        except Exception as e:
            self._send(200, json.dumps({"error": f"{type(e).__name__}: {e}"},
                                       ensure_ascii=False).encode())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="参数自检的网页实时反馈")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"[nl_check] http://{a.host}:{a.port}  （Ctrl+C 退出）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
