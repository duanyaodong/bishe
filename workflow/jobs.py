# -*- coding: utf-8 -*-
"""后台任务：提交长流程，返回 job_id；轮询状态，避免 LLM 同步等 1 小时。"""
import json
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = os.path.join(ROOT, "out", "jobs")
_PROCS = {}


def start(cmd, name="workflow"):
    os.makedirs(JOBS, exist_ok=True)
    jid = time.strftime("%Y%m%d-%H%M%S") + f"-{name}"
    d = os.path.join(JOBS, jid); os.makedirs(d, exist_ok=True)
    log = open(os.path.join(d, "run.log"), "w", encoding="utf-8")
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
    env.pop("NOLICENSECHECK", None)
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    _PROCS[jid] = (p, log)
    json.dump({"id": jid, "pid": p.pid, "cmd": cmd, "status": "running",
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "dir": d},
              open(os.path.join(d, "job.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return jid


def status(jid):
    d = os.path.join(JOBS, jid)
    p = os.path.join(d, "job.json")
    if not os.path.exists(p):
        return {"ok": False, "error": f"no job {jid}"}
    meta = json.load(open(p, encoding="utf-8"))
    proc = _PROCS.get(jid, (None, None))[0]
    if proc is not None:
        rc = proc.poll()
        if rc is not None and meta.get("status") == "running":
            meta["status"] = "done" if rc == 0 else "failed"
            meta["exit_code"] = rc
            json.dump(meta, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    elif meta.get("status") == "running":
        # 进程不在本进程表里：用 pid 是否存活做粗判
        try:
            os.kill(meta["pid"], 0)
        except OSError:
            meta["status"] = "unknown"
    log = os.path.join(d, "run.log")
    tail = ""
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as f:
            tail = f.read()[-1500:]
    state = os.path.join(d, "state.json")
    return {"ok": True, **{k: meta.get(k) for k in
                           ("id", "status", "pid", "exit_code", "started", "dir")},
            "log_tail": tail, "state": state if os.path.exists(state) else None}
