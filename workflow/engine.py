# -*- coding: utf-8 -*-
"""端到端工作流引擎：采样→建模→FEA→Cd→合并 registry→训练→优化→验证→失败回填。

设计目标：异常不靠人工，全部有固定策略：
- LLM 解析失败：调用方降级到确定性两层采样（本引擎 sample 不依赖 LLM）；
- FEA 部分失败：只要 n_ok>0 就继续 Cd/训练，并记录 n_fail；
- 新批次自动并入最近 registry，避免“只训练最新批次”；
- 局部 u 模型样本不足：自动降低阈值重训；
- 验证 >15%：自动把验证批次并入 registry、重训、重优化，最多 max_rounds。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "sampling"), os.path.join(ROOT, "rag")):
    if p not in sys.path:
        sys.path.insert(0, p)

PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PYFEA = os.path.join(ROOT, ".venv_fea", "Scripts", "python.exe")


class WorkflowEngine:
    def __init__(self, fixed=None, n=240, out_root="out", seed=1,
                 max_rounds=2, base_dir=None, u_accept=0.15):
        self.fixed = fixed or {}
        self.n = int(n)
        self.seed = int(seed)
        self.max_rounds = int(max_rounds)
        cfg = {}
        _cfg = os.path.join(ROOT, "config", "workflow.json")
        if os.path.exists(_cfg):
            cfg = json.load(open(_cfg, encoding="utf-8"))
        self.u_accept = float(cfg.get("u_error_accept", u_accept))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.base = os.path.abspath(base_dir or os.path.join(out_root, "workflow", stamp))
        os.makedirs(self.base, exist_ok=True)
        self.state_path = os.path.join(self.base, "state.json")
        self.state = {"base": self.base, "fixed": self.fixed, "n": self.n,
                      "stage": "init", "round": 0, "paths": {}, "errors": []}
        self.prev_registry = self._find_previous_registry()
        self.run_dir = None
        self.sample_csv = None
        self.registry = None
        self.models = None
        self.validation_batches = []
        self.save()

    # ---------------------------------------------------------------- utils
    def save(self):
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)

    def _run(self, cmd, timeout=3600, env=None):
        e = dict(os.environ)
        e.pop("NOLICENSECHECK", None)
        e["PYTHONIOENCODING"] = "utf-8"
        if env:
            e.update(env)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout)
        return proc, round(time.time() - t0, 1)

    def _latest_dir(self, root, need=("manifest.json",)):
        best = None
        if not os.path.isdir(root):
            return None
        for d in os.listdir(root):
            p = os.path.join(root, d)
            if os.path.isdir(p) and all(os.path.exists(os.path.join(p, f)) for f in need):
                m = os.path.getmtime(os.path.join(p, need[0]))
                if best is None or m > best[0]:
                    best = (m, p)
        return best[1] if best else None

    def _find_previous_registry(self):
        best = None
        root = os.path.join(ROOT, "out")
        for base, _dirs, files in os.walk(root):
            if "manifest.json" in files and "fea_results.csv" in files \
                    and "cd_empirical.csv" in files and "registry" in base.lower():
                try:
                    n = sum(1 for r in csv.DictReader(
                        open(os.path.join(base, "fea_results.csv"), encoding="utf-8-sig"))
                        if str(r.get("ok", "")).lower() == "true")
                except Exception:  # noqa: BLE001
                    continue
                if n < 30:
                    continue
                m = os.path.getmtime(os.path.join(base, "fea_results.csv"))
                if best is None or m > best[0]:
                    best = (m, base)
        return best[1] if best else None

    def _set_stage(self, stage, **kw):
        self.state.update(stage=stage, **kw)
        self.save()

    # ---------------------------------------------------------------- stages
    def sample(self):
        import sample_from_nl as S
        self._set_stage("sample")
        r = S.run(raw_json={"fixed": self.fixed, "ranges": {}, "n_samples": self.n},
                  n=self.n, seed=self.seed, quiet=True,
                  out_dir=os.path.join(self.base, "sample"), pipeline="slice")
        if not r.get("ok"):
            raise RuntimeError(f"采样失败：{r.get('reason')}")
        self.sample_csv = os.path.join(self.base, "sample", "samples.csv")
        self.state["paths"]["samples"] = self.sample_csv
        self.state["zones"] = r.get("samples", {}).get("zones")
        self.save()
        return self.sample_csv

    def model(self):
        self._set_stage("model")
        self._run([PY, os.path.join(ROOT, "aircraft.py"), "--from-csv", self.sample_csv,
                   "--out", os.path.join(self.base, "runs")], timeout=3600)
        self.run_dir = self._latest_dir(os.path.join(self.base, "runs"))
        if not self.run_dir:
            raise RuntimeError("建模没有产出 manifest")
        self.state["paths"]["run"] = self.run_dir
        self.save()
        return self.run_dir

    def fea(self):
        self._set_stage("fea")
        man = os.path.join(self.run_dir, "manifest.json")
        proc, sec = self._run([PYFEA, os.path.join(ROOT, "fea", "run_frames_batch.py"),
                               "--manifest", man, "--smrtsize", "1"], timeout=7200)
        res_json = os.path.join(self.run_dir, "fea_results.json")
        if not os.path.exists(res_json):
            raise RuntimeError("FEA 无结果：" + (proc.stderr or "")[-300:])
        summ = json.load(open(res_json, encoding="utf-8"))
        n_ok = int(summ.get("n_ok", 0))
        n_fail = int(summ.get("n_fail", 0))
        self.state["fea"] = {"n_ok": n_ok, "n_fail": n_fail, "elapsed_s": sec}
        self.save()
        if n_ok <= 0:
            raise RuntimeError(f"FEA 全部失败：{n_ok}/{n_fail}")
        # 部分失败不中断，继续 Cd/训练
        return n_ok, n_fail

    def cd(self):
        self._set_stage("cd")
        proc, sec = self._run([PY, os.path.join(ROOT, "aero", "empirical_cd.py"),
                               "--manifest", os.path.join(self.run_dir, "manifest.json")],
                              timeout=600)
        cd = os.path.join(self.run_dir, "cd_empirical.csv")
        if not os.path.exists(cd):
            raise RuntimeError("Cd 生成失败：" + (proc.stderr or "")[-300:])
        self.state["cd_elapsed_s"] = sec
        self.save()
        return cd

    def train(self, round_no=1):
        self._set_stage("train", round=round_no)
        batches = [self.run_dir] + self.validation_batches
        prev = self.prev_registry
        if prev and os.path.abspath(prev) not in [os.path.abspath(b) for b in batches]:
            batches = [prev] + batches
        out = os.path.join(self.base, f"registry_r{round_no}")
        self._run([PY, os.path.join(ROOT, "surrogate", "registry.py"),
                   "--batch", *batches, "--out", out], timeout=1800)
        self.registry = os.path.join(out, "manifest.json")
        models = os.path.join(self.base, f"surrogate_r{round_no}")
        self._run([PY, os.path.join(ROOT, "surrogate", "train_surrogate.py"),
                   "--manifest", self.registry, "--empirical",
                   "--cd-file", os.path.join(out, "cd_empirical.csv"),
                   "--out", models, "--trend", "auto", "--accept-metric", "medape",
                   "--log-y", "auto", "--bounds-profile", "expanded",
                   "--cv-folds", "3", "--cv-repeats", "3", "--nugget", "0.01",
                   "--local-u-min", "12"], timeout=7200)
        self.models = os.path.join(models, "models")
        rep = json.load(open(os.path.join(models, "surrogate_report.json"), encoding="utf-8"))
        local = rep.get("responses", {}).get("u_avg_mm", {}).get("local_u")
        # 样本仍不足则再降阈值重训一次
        if local is None:
            self.state["errors"].append("u 局部模型样本不足，降阈值到 8 重训")
            self._run([PY, os.path.join(ROOT, "surrogate", "train_surrogate.py"),
                       "--manifest", self.registry, "--empirical",
                       "--cd-file", os.path.join(out, "cd_empirical.csv"),
                       "--out", models, "--trend", "auto", "--accept-metric", "medape",
                       "--log-y", "auto", "--bounds-profile", "expanded",
                       "--cv-folds", "3", "--cv-repeats", "3", "--nugget", "0.01",
                       "--local-u-min", "8"], timeout=7200)
        self.state["paths"]["registry"] = out
        self.state["paths"]["models"] = self.models
        self.save()
        return self.models

    def optimize(self, round_no=1):
        self._set_stage("optimize", round=round_no)
        out = os.path.join(self.base, f"optimization_r{round_no}")
        self._run([PY, os.path.join(ROOT, "optimization", "nsga2.py"),
                   "--manifest", self.registry, "--models", self.models, "--out", out,
                   "--pop", "150", "--gen", "200", "--lcb-k", "1.5",
                   "--bounds-profile", "expanded"], timeout=3600)
        self.state["paths"][f"pareto_r{round_no}"] = os.path.join(out, "pareto_front.csv")
        self.save()
        return os.path.join(out, "pareto_front.csv")

    def validate(self, round_no=1):
        self._set_stage("validate", round=round_no)
        val = os.path.join(self.base, f"validation_r{round_no}")
        pareto = self.state["paths"][f"pareto_r{round_no}"]
        self._run([PY, os.path.join(ROOT, "optimization", "validate_pareto.py"),
                   "--pareto", pareto, "--exclude-manifest", self.registry,
                   "--out", os.path.join(val, "validation_points.csv")], timeout=600)
        self._run([PY, os.path.join(ROOT, "aero", "infill_to_samples.py"),
                   "--infill", os.path.join(val, "validation_points.csv")], timeout=600)
        run = os.path.join(self.base, f"validation_run_r{round_no}")
        if os.path.exists(run):
            shutil.rmtree(run)
        # MAPDL 长路径风险：放 out/wf_val_* 短目录
        run = os.path.join(ROOT, "out", f"wf_val_{os.path.basename(self.base)}_r{round_no}")
        if os.path.exists(run):
            shutil.rmtree(run)
        self._run([PY, os.path.join(ROOT, "aircraft.py"),
                   "--from-csv", os.path.join(val, "samples_infill.csv"),
                   "--out", run, "--flat"], timeout=900)
        self._run([PYFEA, os.path.join(ROOT, "fea", "run_frames_batch.py"),
                   "--manifest", os.path.join(run, "manifest.json"),
                   "--smrtsize", "1", "--validation-stress"], timeout=1800)
        self._run([PY, os.path.join(ROOT, "aero", "empirical_cd.py"),
                   "--manifest", os.path.join(run, "manifest.json")], timeout=600)
        pred = list(csv.DictReader(open(os.path.join(val, "validation_points.csv"),
                                        encoding="utf-8-sig")))
        act = list(csv.DictReader(open(os.path.join(run, "fea_results.csv"),
                                       encoding="utf-8-sig")))
        rows = []
        for p, a in zip(pred, act):
            if str(a.get("ok", "")).lower() != "true":
                continue
            e_u = 100 * (float(p["u_avg_mm"]) - float(a["u_avg_mm"])) / float(a["u_avg_mm"])
            e_m = 100 * (float(p["mass_total_g"]) - float(a["mass_total_g"])) / float(a["mass_total_g"])
            rows.append({"reason": p["reason"], "arm_t": float(p["arm_t"]),
                         "u_true": float(a["u_avg_mm"]), "u_pred": float(p["u_avg_mm"]),
                         "u_err": round(e_u, 2), "mass_err": round(e_m, 2),
                         "sigma_max": a.get("sigma_max_mpa")})
        ok = bool(rows) and all(abs(r["u_err"]) <= self.u_accept * 100 for r in rows) \
            and all(abs(r["mass_err"]) <= 10.0 for r in rows)
        report = {"round": round_no, "points": rows, "ok": ok,
                  "u_accept_pct": self.u_accept * 100}
        path = os.path.join(val, "validation_report.json")
        os.makedirs(val, exist_ok=True)
        json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        self.state["paths"][f"validation_r{round_no}"] = path
        self.state["last_validation"] = report
        self.save()
        self.validation_batches.append(run)
        return report

    # ---------------------------------------------------------------- run
    def run(self):
        self.sample(); self.model(); self.fea(); self.cd()
        last = None
        for r in range(1, self.max_rounds + 1):
            self.train(r); self.optimize(r); last = self.validate(r)
            if last["ok"]:
                self._set_stage("done", round=r)
                return {"ok": True, "base": self.base, "rounds": r,
                        "validation": last, "state": self.state_path}
            self.state["errors"].append(f"第 {r} 轮验证未过，回填验证批次重训")
            self.save()
        self._set_stage("failed", round=self.max_rounds)
        return {"ok": False, "base": self.base, "rounds": self.max_rounds,
                "validation": last, "state": self.state_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", default="L=300,D=60")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--out-root", default="out/chat")
    ap.add_argument("--base-dir", default="")
    args = ap.parse_args()
    fixed = {}
    for kv in args.fixed.split(","):
        k, v = kv.split("=")
        fixed[k.strip()] = float(v)
    eng = WorkflowEngine(fixed=fixed, n=args.n, seed=args.seed,
                         max_rounds=args.max_rounds, out_root=args.out_root,
                         base_dir=args.base_dir)
    r = eng.run()
    print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
