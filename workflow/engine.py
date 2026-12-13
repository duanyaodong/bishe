# -*- coding: utf-8 -*-
"""端到端工作流引擎（带异常恢复 / resume / 独立测试集排除）。

流程：采样→建模→FEA（失败重试/>5%阻断）→Cd→覆盖补点→合并 registry（去重/排除 holdout）
      →训练→NSGA-II→独立验证→失败回填重训。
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
HOLDOUT = os.path.join(ROOT, "data", "holdout_final2", "test_designs.csv")
ALL8 = ["L", "D", "wheelbase", "a_ratio", "c_ratio", "n", "arm_t", "arm_w"]
COVER_BAND = (4.5, 6.0)
COVER_MIN = 20


def join_validation(pred, act, u_accept_pct=15.0, mass_accept_pct=10.0):
    """按 8 维设计键把"代理预测"和"FEA 真值"配对，返回验证报告。

    P0-2：旧实现 ``zip(pred, act)`` 按行配对。只要两边行序不同（择点阶段
    已按约束过滤、FEA 会跳过失败点），配到的就是不同设计，算出来的误差
    与模型无关。此外 LCB 值（mean−kσ）绝不能当作预测值去对真值比较，
    这里点误差只用 μ，LCB 的覆盖率单独统计。
    """
    # 容差配对：择点 CSV 里是全精度设计值，而 FEA 侧的 designs 经过
    # infill_to_samples 的 %.6g 写出（197.695183 → 197.695），直接按 5 位小数
    # 取整做键会全部配不上。距离用各维相对差的最大值，阈值 5e-4。
    acts = [a for a in act if str(a.get("ok", "")).lower() == "true"]
    used = [False] * len(acts)

    def _match(p, tol=5e-4):
        best, bi, bd = None, -1, 9e9
        for j, a in enumerate(acts):
            if used[j]:
                continue
            d = max(abs(float(p[c]) - float(a[c])) / max(abs(float(p[c])), 1e-9)
                    for c in ALL8)
            if d < bd:
                best, bi, bd = a, j, d
        if best is None or bd > tol:
            return None
        used[bi] = True
        return best

    rows, unmatched = [], []
    n_lcb = n_lcb_hit = 0
    for p in pred:
        a = _match(p)
        if a is None:
            unmatched.append({"case": p.get("case"),
                              "design": {c: p.get(c) for c in ALL8}})
            continue
        u_mu = float(p.get("u_avg_mm_mu") or p["u_avg_mm"])
        m_mu = float(p.get("mass_total_g_mu") or p["mass_total_g"])
        u_true = float(a["u_avg_mm"])
        eu = 100 * (u_mu - u_true) / u_true
        em = 100 * (m_mu - float(a["mass_total_g"])) / float(a["mass_total_g"])
        rec = {"reason": p.get("reason"), "arm_t": float(p["arm_t"]),
               "u_true": u_true, "u_pred_mu": u_mu, "u_err": round(eu, 2),
               "mass_true": float(a["mass_total_g"]), "mass_pred_mu": m_mu,
               "mass_err": round(em, 2), "sigma_max": a.get("sigma_max_mpa")}
        if p.get("u_avg_mm_lcb"):
            n_lcb += 1
            rec["u_pred_lcb"] = float(p["u_avg_mm_lcb"])
            if float(p["u_avg_mm_lcb"]) <= u_true:
                n_lcb_hit += 1
                rec["lcb_covers_truth"] = True
        rows.append(rec)
    ok = bool(rows) and all(abs(r["u_err"]) <= u_accept_pct for r in rows) \
        and all(abs(r["mass_err"]) <= mass_accept_pct for r in rows)
    uerrs = sorted(abs(r["u_err"]) for r in rows)
    return {"points": rows, "ok": ok, "u_accept_pct": u_accept_pct,
            "n_pred": len(pred), "n_joined": len(rows),
            "n_unmatched": len(unmatched), "unmatched": unmatched,
            "u_err_max_abs": round(uerrs[-1], 2) if uerrs else None,
            "u_err_median_abs": round(uerrs[len(uerrs) // 2], 2) if uerrs else None,
            "lcb_points": n_lcb,
            "lcb_coverage": (round(n_lcb_hit / n_lcb, 4) if n_lcb else None)}


class WorkflowEngine:
    def __init__(self, fixed=None, n=240, out_root="out", seed=1,
                 max_rounds=2, base_dir=None, resume=False, sampling_scheme="legacy"):
        self.fixed = fixed or {}
        self.n = int(n); self.seed = int(seed); self.max_rounds = int(max_rounds)
        cfg = {}
        _cfg = os.path.join(ROOT, "config", "workflow.json")
        if os.path.exists(_cfg):
            cfg = json.load(open(_cfg, encoding="utf-8"))
        self.sampling_scheme = sampling_scheme if sampling_scheme != "legacy" else cfg.get("sampling_scheme", "legacy")
        self.active_frac = float(cfg.get("active_frac", 0.2)) if self.sampling_scheme == "c" else 0.0
        self.use_prev = bool(cfg.get("use_previous_registry", True))
        if self.sampling_scheme == "c":
            self.prev_registry = None   # 方案 C 走干净实验，避免旧数据影响主动学习
        self.u_accept = float(cfg.get("u_error_accept", 0.15))
        # 网格一致性（P2-13）：单元尺度必须来自配置而不是散落的 "1"
        self.fea_smrtsize = int(cfg.get("fea_smrtsize", 1))
        self.fea_elem_size = cfg.get("fea_elem_size") or None
        self.train_cfg = {}
        _tcfg = os.path.join(ROOT, "config", "train.json")
        if os.path.exists(_tcfg):
            self.train_cfg = json.load(open(_tcfg, encoding="utf-8"))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.base = os.path.abspath(base_dir or os.path.join(ROOT, out_root, "workflow", stamp))
        os.makedirs(os.path.join(self.base, "logs"), exist_ok=True)
        self.state_path = os.path.join(self.base, "state.json")
        if resume and os.path.exists(self.state_path):
            self.state = json.load(open(self.state_path, encoding="utf-8"))
        else:
            self.state = {"base": self.base, "fixed": self.fixed, "n": self.n,
                          "stage": "init", "round": 0, "paths": {},
                          "completed": [], "errors": []}
        if self.sampling_scheme == "c":
            self.prev_registry = None
        else:
            self.prev_registry = self.state.get("prev_registry") or self._find_previous_registry()
        self.state["prev_registry"] = self.prev_registry
        self.run_dir = self.state.get("paths", {}).get("run")
        self.sample_csv = self.state.get("paths", {}).get("samples")
        self.registry = None
        self.models = None
        self.validation_batches = list(self.state.get("validation_batches", []))
        self.supplement_batches = list(self.state.get("supplement_batches", []))
        self.active_batches = list(self.state.get("active_batches", []))
        self.save()

    # ---------------------------------------------------------------- utils
    def save(self):
        self.state["validation_batches"] = self.validation_batches
        self.state["supplement_batches"] = self.supplement_batches
        self.state["active_batches"] = self.active_batches
        json.dump(self.state, open(self.state_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)

    def _log(self, name, text):
        p = os.path.join(self.base, "logs", f"{name}.log")
        with open(p, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def _run(self, cmd, stage, timeout=3600, allow_fail=False):
        e = dict(os.environ); e.pop("NOLICENSECHECK", None)
        e["PYTHONIOENCODING"] = "utf-8"
        t0 = time.time()
        self._log(stage, "$ " + " ".join(str(x) for x in cmd))
        proc = subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=timeout)
        sec = round(time.time() - t0, 1)
        self._log(stage, f"[exit {proc.returncode}] {sec}s\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        if proc.returncode and not allow_fail:
            raise RuntimeError(f"{stage} 失败(exit {proc.returncode})：" +
                               (proc.stderr or proc.stdout or "")[-500:])
        return proc, sec

    def _mesh_args(self):
        """FEA 网格参数（唯一来源 config/workflow.json）。"""
        if self.fea_elem_size:
            return ["--elem-size", str(self.fea_elem_size)]
        return ["--smrtsize", str(self.fea_smrtsize)]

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
        for base, _d, files in os.walk(os.path.join(ROOT, "out")):
            if base.startswith(self.base):
                continue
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
        self.state.update(stage=stage, **kw); self.save()

    def _done(self, name):
        return name in self.state.get("completed", [])

    def _mark(self, name):
        if name not in self.state["completed"]:
            self.state["completed"].append(name)
        self.save()

    # ---------------------------------------------------------------- stages
    def sample(self):
        if self._done("sample"):
            return self.sample_csv
        self._set_stage("sample")
        import sample_from_nl as S
        r = S.run(raw_json={"fixed": self.fixed, "ranges": {}, "n_samples": self.n},
                  n=self.n, seed=self.seed, quiet=True,
                  out_dir=os.path.join(self.base, "sample"),
                  pipeline=("c" if self.sampling_scheme == "c" else "slice"),
                  active_frac=(self.active_frac if self.sampling_scheme == "c" else 0.0))
        if not r.get("ok"):
            raise RuntimeError(f"采样失败：{r.get('reason')}")
        self.sample_csv = os.path.join(self.base, "sample", "samples.csv")
        self.state["paths"]["samples"] = self.sample_csv
        self.state["zones"] = r.get("samples", {}).get("zones")
        self.state["active_pending"] = int(r.get("samples", {}).get("active_pending") or 0)
        self._mark("sample"); return self.sample_csv

    def model(self):
        if self._done("model") and self.run_dir:
            return self.run_dir
        self._set_stage("model")
        self._run([PY, os.path.join(ROOT, "aircraft.py"), "--from-csv", self.sample_csv,
                   "--out", os.path.join(self.base, "runs")], "model", timeout=3600)
        self.run_dir = self._latest_dir(os.path.join(self.base, "runs"))
        if not self.run_dir:
            raise RuntimeError("建模没有产出 manifest")
        self.state["paths"]["run"] = self.run_dir
        self._mark("model"); return self.run_dir

    def _retry_failed(self):
        csv_path = os.path.join(self.run_dir, "fea_results.csv")
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
        failed = [r for r in rows if str(r.get("ok", "")).lower() != "true"]
        if not failed:
            return 0, []
        man = json.load(open(os.path.join(self.run_dir, "manifest.json"), encoding="utf-8-sig"))
        keep = {r["case"] for r in failed}
        sub = [c for c in man["cases"] if c.get("case") in keep]
        rdir = os.path.join(ROOT, "out", f"wf_retry_{os.path.basename(self.base)}")
        shutil.rmtree(rdir, ignore_errors=True); os.makedirs(rdir)
        sman = {"run_dir": man.get("run_dir", self.run_dir), "cases": sub}
        json.dump(sman, open(os.path.join(rdir, "manifest.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        proc, _ = self._run([PYFEA, os.path.join(ROOT, "fea", "run_frames_batch.py"),
                             "--manifest", os.path.join(rdir, "manifest.json"),
                             *self._mesh_args(),
                             "--out", rdir], "fea_retry", timeout=3600, allow_fail=True)
        rr = os.path.join(rdir, "fea_results.csv")
        if not os.path.exists(rr):
            return 0, [r.get("error", "") for r in failed]
        new = {r["case"]: r for r in csv.DictReader(open(rr, encoding="utf-8-sig"))}
        merged = 0; errors = []
        for r in rows:
            n = new.get(r["case"])
            if n and str(n.get("ok", "")).lower() == "true":
                r.update(n); merged += 1
            elif str(r.get("ok", "")).lower() != "true":
                errors.append(r.get("error", ""))
        fields = list(rows[0].keys()) if rows else []
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        return merged, errors

    def fea(self):
        if self._done("fea"):
            return self.state.get("fea", {})
        self._set_stage("fea")
        man = os.path.join(self.run_dir, "manifest.json")
        fcmd = [PYFEA, os.path.join(ROOT, "fea", "run_frames_batch.py"),
                "--manifest", man, *self._mesh_args()]
        if os.path.exists(os.path.join(self.run_dir, "fea_results.csv")):
            fcmd.append("--resume")
        self._run(fcmd, "fea", timeout=7200, allow_fail=True)
        rows = list(csv.DictReader(open(os.path.join(self.run_dir, "fea_results.csv"),
                                        encoding="utf-8-sig")))
        n_ok = sum(1 for r in rows if str(r.get("ok", "")).lower() == "true")
        n_fail = len(rows) - n_ok
        merged, errors = self._retry_failed()
        n_ok = sum(1 for r in csv.DictReader(open(os.path.join(self.run_dir, "fea_results.csv"),
                                                encoding="utf-8-sig"))
                   if str(r.get("ok", "")).lower() == "true")
        n_fail = len(rows) - n_ok
        info = {"n_ok": n_ok, "n_fail": n_fail, "retry_ok": merged,
                "failure_reasons": [e for e in errors if e][:5]}
        self.state["fea"] = info
        self.save()
        if n_ok <= 0:
            raise RuntimeError("FEA 全部失败")
        if n_fail / max(1, n_ok + n_fail) > 0.05:
            raise RuntimeError(f"FEA 失败率 {n_fail}/{n_ok+n_fail} > 5%，阻止进入优化")
        self._mark("fea"); return info

    def cd(self):
        if self._done("cd"):
            return
        self._set_stage("cd")
        self._run([PY, os.path.join(ROOT, "aero", "empirical_cd.py"),
                   "--manifest", os.path.join(self.run_dir, "manifest.json")], "cd", timeout=600)
        self._mark("cd")

    def _arm_count(self, lo, hi):
        n = 0
        paths = [self.run_dir] + self.validation_batches + self.supplement_batches
        if self.prev_registry:
            paths.append(self.prev_registry)
        for p in paths:
            mp = os.path.join(p, "manifest.json")
            if not os.path.exists(mp):
                continue
            try:
                man = json.load(open(mp, encoding="utf-8-sig"))
                for c in man.get("cases", []):
                    if c.get("ok") and lo <= float(c["design"]["arm_t"]) < hi:
                        n += 1
            except Exception:  # noqa: BLE001
                pass
        return n

    def _build_batch(self, csv_path, tag):
        self._run([PY, os.path.join(ROOT, "aircraft.py"), "--from-csv", csv_path,
                   "--out", os.path.join(self.base, f"runs_{tag}")], f"model_{tag}", timeout=1800)
        rd = self._latest_dir(os.path.join(self.base, f"runs_{tag}"))
        if not rd:
            raise RuntimeError(f"{tag} 建模失败")
        self._run([PYFEA, os.path.join(ROOT, "fea", "run_frames_batch.py"),
                   "--manifest", os.path.join(rd, "manifest.json"), *self._mesh_args()],
                  f"fea_{tag}", timeout=3600, allow_fail=True)
        self._run([PY, os.path.join(ROOT, "aero", "empirical_cd.py"),
                   "--manifest", os.path.join(rd, "manifest.json")], f"cd_{tag}", timeout=600)
        return rd

    def build_active(self):
        pending = int(self.state.get("active_pending") or 0)
        if pending <= 0:
            return None
        self._set_stage("active")
        csv_path = os.path.join(self.base, "active_points.csv")
        self._run([PY, os.path.join(ROOT, "sampling", "active_learn.py"),
                   "--manifest", self.registry, "--models", self.models,
                   "--n", str(pending), "--out", csv_path,
                   "--L", str(self.fixed.get("L", 300)),
                   "--D", str(self.fixed.get("D", 60)),
                   "--seed", str(self.seed)], "active_learn", timeout=600)
        rd = self._build_batch(csv_path, "active")
        self.active_batches.append(rd)
        self.state["active_points"] = csv_path
        self.save()
        return rd

    def ensure_coverage(self):
        have = self._arm_count(*COVER_BAND)
        if have >= COVER_MIN:
            self.state["coverage"] = {"band": COVER_BAND, "have": have, "supplemented": 0}
            self.save(); return
        need = COVER_MIN - have
        csv_path = os.path.join(self.base, f"supplement_{need}.csv")
        self._run([PY, os.path.join(ROOT, "sampling", "supplement.py"),
                   "--band", str(COVER_BAND[0]), str(COVER_BAND[1]),
                   "--need", str(need), "--out", csv_path,
                   "--L", str(self.fixed.get("L", 300)), "--D", str(self.fixed.get("D", 60)),
                   "--seed", str(self.seed)], "supplement", timeout=300)
        try:
            rd = self._build_batch(csv_path, "supp")
            self.supplement_batches.append(rd)
            self.state["coverage"] = {"band": COVER_BAND, "have": have,
                                      "supplemented": need}
        except Exception as exc:  # noqa: BLE001
            self.state["errors"].append(f"补点失败：{exc}")
        self.save()

    def train(self, round_no=1):
        tag = f"train_r{round_no}"
        if self._done(tag):
            self.registry = self.state["paths"][f"registry_r{round_no}"]
            self.models = self.state["paths"][f"models_r{round_no}"]
            return self.models
        self._set_stage("train", round=round_no)
        batches = [self.run_dir] + self.validation_batches + self.supplement_batches + self.active_batches
        if self.prev_registry and os.path.abspath(self.prev_registry) not in [os.path.abspath(b) for b in batches]:
            batches = [self.prev_registry] + batches
        out = os.path.join(self.base, f"registry_r{round_no}")
        rcmd = [PY, os.path.join(ROOT, "surrogate", "registry.py"),
                "--batch", *batches, "--out", out, "--mesh-version", "sm1"]
        if os.path.exists(HOLDOUT):
            rcmd += ["--exclude-csv", HOLDOUT]
        self._run(rcmd, tag + "_registry", timeout=1800)
        self.registry = os.path.join(out, "manifest.json")
        models = os.path.join(self.base, f"surrogate_r{round_no}")
        tc = self.train_cfg
        local_min = int(tc.get("local_u_min", 12))
        tcmd = [PY, os.path.join(ROOT, "surrogate", "train_surrogate.py"),
                "--manifest", self.registry, "--empirical",
                "--cd-file", os.path.join(out, "cd_empirical.csv"),
                "--out", models,
                "--fixed", tc.get("fixed", "L,D"),
                "--trend", tc.get("trend", "auto"),
                "--accept-metric", tc.get("accept_metric", "medape"),
                "--log-y", tc.get("log_y", "auto"),
                "--bounds-profile", tc.get("bounds_profile", "expanded"),
                "--cv-folds", str(tc.get("cv_folds", 3)),
                "--cv-repeats", str(tc.get("cv_repeats", 3)),
                "--cv-block-vars", tc.get("cv_block_vars", "arm_t,wheelbase"),
                "--primary-cv", tc.get("primary_cv", "blocked"),
                "--nugget", str(tc.get("nugget", 1e-3)),
                "--nugget-mode", tc.get("nugget_mode", "fixed"),
                "--nugget-noise", str(tc.get("nugget_noise", 0.0)),
                "--local-u-min", str(local_min),
                "--local-u-bands", tc.get(
                    "local_u_bands", "[[3,4],[4.5,6],[6,10],[10,17],[17,18]]")]
        self._run(tcmd, tag + "_model", timeout=7200)
        rep = json.load(open(os.path.join(models, "surrogate_report.json"), encoding="utf-8"))
        if rep.get("responses", {}).get("u_avg_mm", {}).get("local_u") is None:
            tcmd[tcmd.index(str(local_min))] = "8"
            self._run(tcmd, tag + "_model2", timeout=7200)
        self.models = os.path.join(models, "models")
        self.state["paths"][f"registry_r{round_no}"] = self.registry
        self.state["paths"][f"models_r{round_no}"] = self.models
        self._mark(tag); return self.models

    def optimize(self, round_no=1):
        tag = f"optimize_r{round_no}"
        if self._done(tag):
            return self.state["paths"][f"pareto_r{round_no}"]
        self._set_stage("optimize", round=round_no)
        out = os.path.join(self.base, f"optimization_r{round_no}")
        tc = self.train_cfg
        ocmd = [PY, os.path.join(ROOT, "optimization", "nsga2.py"),
                "--manifest", self.registry, "--models", self.models, "--out", out,
                "--pop", str(tc.get("optimizer_pop", 150)),
                "--gen", str(tc.get("optimizer_gen", 200)),
                "--objectives", tc.get("objectives", "mass_total_g,u_over_F,Cd"),
                "--lcb-k", str(tc.get("lcb_k", 1.5)),
                "--lcb-targets", tc.get("lcb_targets", "u_avg_mm,u_over_F"),
                "--bounds-profile", tc.get("optimizer_bounds_profile", "expanded")]
        if not bool(tc.get("analytic_cd", True)):
            ocmd.append("--no-analytic-cd")
        self._run(ocmd, tag, timeout=3600)
        p = os.path.join(out, "pareto_front.csv")
        self.state["paths"][f"pareto_r{round_no}"] = p
        self._mark(tag); return p

    def validate(self, round_no=1):
        tag = f"validate_r{round_no}"
        if self._done(tag):
            return self.state.get(f"validation_r{round_no}", {})
        self._set_stage("validate", round=round_no)
        val = os.path.join(self.base, f"validation_r{round_no}")
        pareto = self.state["paths"][f"pareto_r{round_no}"]
        self._run([PY, os.path.join(ROOT, "optimization", "validate_pareto.py"),
                   "--pareto", pareto, "--exclude-manifest", self.registry,
                   "--models", self.models, "--lcb-k", "1.5",
                   "--out", os.path.join(val, "validation_points.csv")],
                  tag + "_select", timeout=600)
        self._run([PY, os.path.join(ROOT, "aero", "infill_to_samples.py"),
                   "--infill", os.path.join(val, "validation_points.csv")], tag + "_csv", timeout=600)
        run = os.path.join(ROOT, "out", f"wf_val_{os.path.basename(self.base)}_r{round_no}")
        shutil.rmtree(run, ignore_errors=True)
        self._run([PY, os.path.join(ROOT, "aircraft.py"),
                   "--from-csv", os.path.join(val, "samples_infill.csv"),
                   "--out", run, "--flat"], tag + "_model", timeout=900)
        self._run([PYFEA, os.path.join(ROOT, "fea", "run_frames_batch.py"),
                   "--manifest", os.path.join(run, "manifest.json"),
                   *self._mesh_args(), "--validation-stress"], tag + "_fea",
                  timeout=1800, allow_fail=True)
        self._run([PY, os.path.join(ROOT, "aero", "empirical_cd.py"),
                   "--manifest", os.path.join(run, "manifest.json")], tag + "_cd", timeout=600)
        pred = list(csv.DictReader(open(os.path.join(val, "validation_points.csv"),
                                        encoding="utf-8-sig")))
        act = list(csv.DictReader(open(os.path.join(run, "fea_results.csv"),
                                       encoding="utf-8-sig")))

        # P0-2：按设计键连接（见 join_validation 的说明）
        report = join_validation(pred, act, self.u_accept * 100)
        report["round"] = round_no
        json.dump(report, open(os.path.join(val, "validation_report.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        self.state[f"validation_r{round_no}"] = report
        self.validation_batches.append(run)
        self._mark(tag); return report

    # ---------------------------------------------------------------- run
    def run(self):
        self.sample(); self.model(); self.fea(); self.cd(); self.ensure_coverage()
        if self.sampling_scheme == "c" and int(self.state.get("active_pending") or 0) > 0:
            # 两阶段主动学习：先训练初始 80%，选 20%，再合并重训
            self.train(1)
            self.build_active()
            self.train(2)
            self.optimize(2)
            last = self.validate(2)
            if last.get("ok"):
                self._set_stage("done", round=2)
                return {"ok": True, "base": self.base, "rounds": 2,
                        "validation": last, "state": self.state_path}
            self._set_stage("failed", round=2)
            return {"ok": False, "base": self.base, "rounds": 2,
                    "validation": last, "state": self.state_path}
        last = None
        for r in range(1, self.max_rounds + 1):
            self.train(r); self.optimize(r); last = self.validate(r)
            if last.get("ok"):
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
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sampling-scheme", default="legacy", choices=["legacy", "c"])
    args = ap.parse_args()
    fixed = {}
    for kv in args.fixed.split(","):
        k, v = kv.split("="); fixed[k.strip()] = float(v)
    eng = WorkflowEngine(fixed=fixed, n=args.n, seed=args.seed,
                         max_rounds=args.max_rounds, out_root=args.out_root,
                         base_dir=args.base_dir or None, resume=args.resume,
                         sampling_scheme=args.sampling_scheme)
    print(json.dumps(eng.run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
