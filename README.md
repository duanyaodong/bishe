# 穿越机多构型设计与结构优化（AI 辅助）

青海大学本科毕设：**基于 AI 辅助的穿越机多构型设计与结构优化研究**。

本仓库是「需求 → 采样 → 建模 → 批量有限元 → 代理模型 → 多目标优化」整条链路的代码与文档。

## 目录

| 路径 | 作用 |
|---|---|
| `sampling/geom_guard.py` | 13 条几何约束的唯一事实源；输出 PASS/FAIL + 归一化 margin |
| `sampling/domain_zones.py` | 域内分块采样器（方式 2：重参数化 + 三区配额 + maximin） |
| `doe.py` | 规格校验、域收缩（程序统设 3%）、三种采样入口 |
| `rag/rule.md` | 采样 Agent 的 system prompt（§3 力学机理、§5 三区划分） |
| `rag/sample_loop.py` | 多轮采样主循环（LLM 给规格 → 采样 → 回喂） |
| `sample_from_nl.py` | 自然语言 → 定值参数 → **定值自检**（不采样）→ 采样 |
| `chat_agent.py` | 对话智能体：LLM 自己调工具（自检 → 采样 → 建模） |
| `web/chat_server.py` | 同一对话的网页版（默认 8771） |
| `experiment3.py` | 四组消融（G1 全域 / G2 只收缩 / G3 只分区 / G4 收缩+分区） |
| `calib_domain_vol.py` | 域体积标定（0.55%~10%） |
| `fea/` | PyMAPDL 批量静力分析脚本 |
| `docs/` | 设计与方法文档（`nl_sampling.md`、`git_workflow.md`） |

## 环境

```powershell
cd D:\vscodeProject\crm
.venv\Scripts\python.exe -c "import sys; print(sys.version)"
# 云端 LLM 需要 key（不入库）：
$env:LLM_API_KEY = (Get-Content rag\llm_key.txt -Raw).Trim()
$env:LLM_PROVIDER = 'deepseek'; $env:LLM_MODEL = 'deepseek-chat'
```

## 从任意目录启动（Windows）

双击 `run_chat.bat` 即可（自动定位项目、读 key、进对话）；命令行也能传参：

```bat
run_chat.bat                      :: 对话智能体（LLM 自己调工具）
```

> 注意：**不要在别的目录直接敲 `.venv\Scripts\python.exe ...`**
> （会报“无法加载模块 .venv”），要么先 `cd D:\vscodeProject\crm`，要么用上面的 bat。

## 快速开始

```powershell
# 1) 自然语言采样（会先做定值自检）
.venv\Scripts\python.exe sample_from_nl.py --text "轴距 250，臂厚 6，臂宽不超过 20" --n 60

# 2) 只做参数自检（不采样）
.venv\Scripts\python.exe sample_from_nl.py --json-file case.json --check-only

# 3) 直接按 CSV 批量建模（机身/机架分开，自动保留最近 5 个批次）
.venv\Scripts\python.exe aircraft.py --from-csv out\chat\sample\samples.csv --out out\model_runs

# 3b) 对上面产出的机架做静力仿真（u_max / sigma_max；需 ANSYS MAPDL）
.venv_fea\Scripts\python.exe fea\run_frames_batch.py --manifest out\model_runs\<批次>\manifest.json

# 4) 对话智能体（命令行 / 网页）
.venv\Scripts\python.exe chat_agent.py
.venv\Scripts\python.exe web\chat_server.py --port 8771

# 6) 四组对照实验（10 次，需云端 key）
.venv\Scripts\python.exe experiment3.py --repeats 10 --n 150 --model deepseek-chat --out out\experiment3
```

## 当前阶段

- **采样阶段：已定稿**。主流程（收缩域 3% + 三区配额）比全域基线省 15% 的采样量、margin 高 31%；
  交付 150/150 全约束通过的样本，三区构成 GOOD/RISK/FILL ≈ 97/45/8。
- **建模 / 有限元 / 优化：进行中**（`fea/` 有单例脚本，批量链路待接通）。

## 版本与提交约定

远程仓库：<https://github.com/duanyaodong/bishe>（私有/公开以仓库设置为准）

见 [docs/git_workflow.md](docs/git_workflow.md)。简版：

```powershell
# 每次「大型修改」后一条命令发布新版本
tools\git_sync.ps1 -Message "采样阶段定稿：四组消融 15 次 + 指标双口径" -Tag v0.2.0
```

- 目录 `out/`、虚拟环境、求解器中间文件、`rag/llm_key.txt` **不入库**（见 `.gitignore`）。
- 实验结论以「种子 + 命令」可复现为准，不靠提交 CSV。
