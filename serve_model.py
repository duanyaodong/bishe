# -*- coding: utf-8 -*-
"""
serve_model.py —— 把建模脚本包成本地 HTTP 服务，供大模型平台当"工具/插件"调用
================================================================================
零依赖（只用标准库），启动：

    d:\\vscodeProject\\crm\\.venv\\Scripts\\python.exe serve_model.py
    # 默认 http://127.0.0.1:8765

接口：

  GET  /health
       -> {"ok": true, "service": "aircraft-builder"}

  POST /generate            Content-Type: application/json
       {"L": 500, "d": 100, "wheelbase": 230, "prop_d": 127}
       -> {"ok": true, "files": ["...aircraft.step", "...aircraft.stl"],
           "out_dir": "...", "mass_g": 997.7, "volume_mm3": {...}, ...}
       -> 参数不合法：{"ok": false, "error": "桨叶与机身相撞：..."}

可选参数：prop_d（桨直径，默认 127）、gap（最小间隙）、out_dir（输出目录）、name（文件名前缀）。

安全：默认只监听 127.0.0.1（本机）。要跨机器/给云平台用，把 --host 0.0.0.0 并用 ngrok/frp
做内网穿透，同时用 --token 设一个口令（请求头 X-Token）。
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import make_model

ROOT = make_model.DEFAULT_ROOT
TOKEN = ""


class Handler(BaseHTTPRequestHandler):
    server_version = "aircraft-builder/1.0"

    # ---------- 工具 ----------
    def _send(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Token")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):        # 简化日志
        print(f"[http] {self.address_string()} {fmt % args}")

    def _authorized(self) -> bool:
        if not TOKEN:
            return True
        return self.headers.get("X-Token") == TOKEN

    # ---------- 路由 ----------
    def do_OPTIONS(self):
        self._send(200, {"ok": True})

    def do_GET(self):
        if self.path.split("?")[0] in ("/health", "/"):
            self._send(200, {"ok": True, "service": "aircraft-builder",
                             "default_root": ROOT})
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/generate":
            self._send(404, {"ok": False, "error": "not found"})
            return
        if not self._authorized():
            self._send(401, {"ok": False, "error": "X-Token 不正确"})
            return

        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except Exception as exc:
            self._send(400, {"ok": False, "error": f"请求体不是合法 JSON：{exc}"})
            return

        need = ["L", "d", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
        missing = [k for k in need if k not in data]
        if missing:
            self._send(400, {"ok": False, "error": f"缺少参数：{', '.join(missing)}",
                             "need": need,
                             "note": "8 个设计变量必须给全（建模层不补默认值）；"
                                     "参数不全请先用采样补齐"})
            return

        out_dir = data.get("out_dir") or None
        if out_dir is None:
            out_dir = os.path.join(ROOT, f"L{float(data['L']):g}_d{float(data['d']):g}"
                                        f"_wb{float(data['wheelbase']):g}")
        try:
            res = make_model.generate(
                L=data["L"], d=data["d"], wheelbase=data["wheelbase"],
                a_ratio=float(data["a_ratio"]), c_ratio=float(data["c_ratio"]),
                n=float(data["n"]), arm_t=float(data["arm_t"]),
                arm_w=float(data["arm_w"]),
                prop_d=float(data.get("prop_d", 127.0)),
                gap=float(data.get("gap", 0.0)),
                out_dir=out_dir,
                name=str(data.get("name", "aircraft")),
                export_stl=bool(data.get("export_stl", True)),
            )
        except Exception as exc:                      # 兜底，保证服务不挂
            self._send(500, {"ok": False, "error": f"内部错误：{exc}"})
            return

        self._send(200 if res.get("ok") else 422, res)


def main(argv=None) -> int:
    global ROOT, TOKEN
    ap = argparse.ArgumentParser(description="建模脚本 HTTP 服务")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址（0.0.0.0 = 局域网可访问）")
    ap.add_argument("--port", type=int, default=8765, help="端口")
    ap.add_argument("--root", default=ROOT, help="模型输出根目录（默认 桌面/穿越机模型）")
    ap.add_argument("--token", default="", help="可选的访问口令（请求头 X-Token）")
    args = ap.parse_args(argv)

    ROOT, TOKEN = args.root, args.token
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"建模服务已启动： http://{args.host}:{args.port}")
    print(f"输出目录： {ROOT}")
    if TOKEN:
        print("已启用口令校验（请求头 X-Token）")
    print("按 Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
