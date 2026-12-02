# 自然语言采样入口：`sample_from_nl.py`

> 用户用中文提需求（可夹带**定值结构参数**）→ LLM 翻译成严格 JSON → 程序校验
> → 合理就采样其余参数；**矛盾就直接报错并说明违反了哪条约束**。

## 一、流程图

```
用户自然语言
   │  "轴距 250，臂厚 6，臂宽别超过 20"
   ▼
① LLM 解析（deepseek-chat，约 2~5 s）
   │  → {"fixed": {"wheelbase": 250, "arm_t": 6},
   │      "ranges": {"arm_w": [15, 20]}, "n_samples": null}
   ▼
② 程序校验（不依赖 LLM，全部是确定性判断）
   │  2.1 键名白名单：只认 8 个规范名，其余进 dropped
   │  2.2 边界：定值必须落在宽边界内
   │  2.3 **定值自检（不采样）**：只用用户给的数代入 13 条约束
   │        └ 全部依赖变量都给全 ⇒ 直接判定；只给一部分 ⇒ 角点枚举
   │          违反 ⇒ **立刻停**，报出违反的约束（与其余变量无关）
   │  2.4 可行性探测：定值自检通过后，才判断"其余变量能否补齐"
   │        └ 其余变量在其允许盒内做 20000 点 LHS，一个 PASS 都没有 ⇒ 不可行
   ▼
③ 分支
   ├─ 矛盾 → 放宽建议（逐个放开某个定值，看能否救活）
   │          → LLM 用中文写「为什么不成立、违反了哪条、怎么改」
   │          → 返回 ok=false + violations + hints + message（退出码 2）
   └─ 合理 → 在切片内拒绝采样 n 个合格样本
              → 打 margin / zone 标签 → CSV + result.json（退出码 0）
```

## 二、LLM 输出契约（程序只认这些键）

```json
{
  "fixed":  {"L": 250.0, "arm_t": 6.0},
  "ranges": {"n": [2.2, 2.5], "arm_w": [15, 20]},
  "n_samples": null,
  "intent": "重型穿越机",
  "unsupported": ["能装 6S 电池"]
}
```

| 键 | 含义 | 程序如何处理 |
|---|---|---|
| `fixed` | 用户给死的**定值** | 采样时钉死，不参与抽样；先做边界 + 可行性校验 |
| `ranges` | 用户给的**区间** | 采样时把该维限制在 `区间 ∩ 宽边界` 内 |
| `n_samples` | 用户要几个样本 | 命令行 `--n` 可覆盖；默认 150 |
| `intent` | 一句话题解 | 原样回显 |
| `unsupported` | 无法落到 8 变量上的要求 | 原样回显（不参与判定） |

**未知键 / 非数值 / 非法区间**不会导致崩溃：进 `parsed.dropped` 并在结果里报告。

## 三、定值自检：只用用户给的数判断 13 条约束（**不采样**）

> 这是"用户给的参数自己是否矛盾"的判定，与"其余变量能不能补齐"是两件事。
> 前者只需算术，后者才需要采样。

**做法**（`check_direct()`）：

1. **依赖探测**：把样本字典换成"缺键就抛异常"的哨兵，逐条约束试调用，
   得到它到底依赖哪几个变量（如 `SLENDER` 依赖 `L`、`D`；`KA_KC` 依赖 `Ka`、`Kc`）。
2. **三态判定**：
   | 状态 | 条件 | 含义 |
   |---|---|---|
   | `violated` | 依赖的变量全部给定，且代入即违反 | **用户给的数本身就不成立** |
   | `violated` | 依赖变量只给定一部分，但**所有角点都违反** | 无论其余变量怎么取都不成立 |
   | `satisfied` | 全部角点都满足 | 只凭定值就满足（其余变量随便取都行） |
   | `undecided` | 有角点满足、有角点违反 | 取决于其余变量，**此处不下结论** |
3. **角点为什么是严格的**：13 条约束对每个变量都是线性/单调的（`L/D`、`Ka+Kc`、
   `(1−Ka−Kc)L − 0.2D − arm_t` 等），极值必在变量取值区间的端点；
   把未定变量取遍 `{下界, 上界}` 的组合即得极值，不需要随机采样。

**例：用户给出 Ka=0.6、Kc=0.3**

```
[违反] 艏艉占比过大   Ka+Kc = 0.6 + 0.3            要求 Ka + Kc ≤ 0.6
[违反] 电池舱长度不足  (1-Ka-Kc)L - 0.2D - arm_t = 35.0 - 8.0 - 3.0
                                                要求 ≥ 90（即使其余变量取最有利值也差 66）
[提示·不判错] Ka = 0.6 超出常见范围 [0.15, 0.30]（越界点也可能合格，故不据此判错）
```

第二条是"连带结论"：`Ka+Kc=0.9` 把等直段压到 `0.1L`，电池舱长度在**最有利的**
其余取值（`L=350`、`D=40`、`arm_t=3`）下也只有 24 mm，仍远低于 90 mm。

**配套开关**：`--check-only` 只做这一步，不跑可行性探测、不采样：

```powershell
.venv\Scripts\python.exe sample_from_nl.py --json-file case.json --check-only
```

返回里新增：

```json
{"direct_check": {"verdict": "VIOLATED",
                  "violated": [{"tag": "KA_KC_TOO_LARGE", "lhs": 90.0, "rhs": 0.6,
                                "expr": "Ka+Kc = 0.6 + 0.3", "formula": "Ka + Kc ≤ 0.6"}],
                  "undecided": [...6 条...], "satisfied": [...5 条...],
                  "items": [ ...13 条逐条明细... ]},
 "message": "参数越界：…\n这组参数自相矛盾：2 条约束被用户给定的值本身违反…\n建议：…"}
```

---

## 四、矛盾判定的三个层次（从快到慢）

| 层 | 判据 | 返回 |
|---|---|---|
| 1. 键名 | 不在 8 个规范名里 | `dropped`（不致命，继续） |
| 2. 边界 | `fixed` 越出宽边界 | `ok=false, reason=BAD_INPUT`，逐条给允许范围 |
| 3. **可行性** | 切片内 20000 点 LHS，0 个 PASS | `ok=false, reason=INFEASIBLE` |

第 3 层是核心：**它不猜"哪个约束冲突"，而是用采样证明"不存在可行解"**，然后把失败标签的分布作为证据。

返回结构：

```json
{"ok": false, "reason": "INFEASIBLE",
 "violations": [{"tag": "SLENDER_TOO_HIGH", "tag_cn": "机身过细长",
                 "count": 17652, "share": 63.0}, ...],
 "hints": [{"release": "L", "msg": "把 机身长度 mm 放开到 [200, 350] 后约束可满足"}, ...],
 "message": "…LLM 写的中文解释（失败时用模板兜底）…"}
```

## 五、返回值里的 `warnings`（不致命但要说）

如果定值让**工程优值区（GOOD）不可达**，采样仍会成功，但会带一条警告：

> `arm_w/arm_t 只能在 [2.50, 3.33]，而 GOOD 区要求 [1.5, 2.0] → GOOD 区不可达`

（例：把 `arm_t` 钉在 6 mm，而 `arm_w` 下限是 15 mm，比值必然 ≥ 2.5。）

## 六、用法

```powershell
cd D:\vscodeProject\crm
$env:LLM_API_KEY = (Get-Content rag\llm_key.txt -Raw).Trim()
$env:LLM_PROVIDER = 'deepseek'; $env:LLM_MODEL = 'deepseek-chat'

# 正常：自然语言 → 解析 → 校验 → 采样
.venv\Scripts\python.exe sample_from_nl.py ^
    --text "重型机，轴距 250mm，臂厚 6mm，臂宽不超过 20，其余你定" --n 80 --out out\nl_demo

# 跳过 LLM 解析，直接给 JSON（回归测试用）
.venv\Scripts\python.exe sample_from_nl.py --json-file case.json

```

产物：`<out>/result.json`、`<out>/samples.csv`（8 变量 + margin + zone）。

> 解析与采样域生成都依赖云端 LLM；没有 `LLM_API_KEY` 会直接报错，不再有离线兜底。

## 七、验收测试矩阵（实测）

| # | 输入 | 预期 | 实测 |
|---|---|---|---|
| 1 | 轴距 250、臂厚 6，其余你定 | 可行 | ✅ 切片合格率 52.5%，50/50 交付（判 124 点） |
| 2 | L=340、D=45 | 矛盾 | ✅ `INFEASIBLE`，`SLENDER_TOO_HIGH` 63%、`ARM_W_BODY_RADIUS` 24%；LLM 给出"直径至少 49 mm" |
| 3 | L=200、D=100 | 矛盾 | ✅ `INFEASIBLE`（短粗，L/D=2 < 3） |
| 4 | L=400 | 越界 | ✅ `BAD_INPUT`：`机身长度 mm = 400 超出允许范围 [200, 350]` |
| 5 | 8 个变量全给（可行点） | 只验证不采样 | ✅ 返回 1 个样本、zone=GOOD、margin 0.215 |
| 6 | 8 个变量全给（不可行点） | 矛盾 | ✅ `INFEASIBLE`，"8 个变量都被指定为定值" |
| 7 | 臂厚 6 + 臂宽 ≤ 20 | 可行但 GOOD 不可达 | ✅ 带 `warnings`：比值只能 [2.5, 3.33] |

**定值自检（`--check-only`，实测）**

| # | 只给这些定值 | 越界 | 直接违反的约束 | 结论 |
|---|---|---|---|---|
| A | Ka=0.6, Kc=0.3 | Ka 超 [0.15,0.30] | `KA_KC_TOO_LARGE`、`BATT_AXIAL`（连带） | ❌ |
| B | L=250 | — | 无（6 条待定） | ✅ |
| C | arm_w=30 | arm_w 超 [15,27] | `ARM_W_MOTOR` | ❌ |
| D | Ka=Kc=0.25 | — | 无 | ✅ |
| E | L=340, D=45 | — | `SLENDER_TOO_HIGH` | ❌ |
| F | L=200, D=100 | — | `SLENDER_TOO_LOW` | ❌ |
| G | D=38 | D 超 [40,100] | `FC_SPACE`、`BATT_RADIAL` | ❌ |
| H | Ka=Kc=0.28 | — | 无（和 0.56 < 0.6） | ✅ |

## 八、与主管线的接口（**已接入**）

`sample_from_nl.run(..., pipeline="main")` 会走 **G4 主流程**：

```
用户定值 + 区间
   │
   ├─ 调 sample_loop 的第 1 轮提示词（P_ROUND1）拿 domain + zones
   │   （提示词里会附上「用户已固定的参数」，让域放在定值周围）
   ├─ doe.validate_spec：权重带 / RISK 上界 / 体积强制 3%（定值维不计入，按自由维算）
   └─ doe.sample_by_spec(..., fixed=定值)
        └─ domain_zones.sample_domain_zones(fixed=...)
             · 定值维的域被收成零宽 [v, v]
             · 重参数化自动退化：L/D 谓词在 L 固定时反解 D = L/r
             · 配额（65/30/5）+ overshoot 1.15 + maximin 挑点，全部照旧
```

- 命令行：`--pipeline main`（不加则用旧的切片采样 `slice`）
- 对话入口：`chat_agent` 的 `run_sampling` **默认就是 main**，失败自动回退 slice

**实测（定值 wheelbase=250、arm_t=6，n=40）**：

| 指标 | 主流程 | 切片采样（旧） |
|---|---|---|
| 判定数 N | 63~87 | 74 |
| 池内合格率 | 63.5%~94% | 54% |
| 分区构成 | **GOOD 26 / RISK 11 / FILL 3** | 无配额（事后贴标） |

**两个要注意的点**：

1. 若域与定值错开（例如 arm_t 定死后无法满足 GOOD 的宽厚比），该区会为空，
   缺口由 `FILL_BACKFILL` 回填——报告里会显式给出 `GOOD 区在给定定值下为空` 的警告，不掩盖。
2. 因此 `P_ROUND1` 现在会收到「用户已固定参数」上下文；模型据此把域放到定值附近。

## 九、已知局限

- 可行性探测是**采样证明**：20000 点全失败 ⇒ *很可能*矛盾，但不构成数学证明
  （对本题几何约束够用；若要严格，可对 13 条约束做区间算术）；
- LLM 解释文案可能引用 `share` 数字，属于"程序给证据、模型组织语言"，**数字以后者为准**；
- 暂不支持"用户要求某个派生量"（如"L/D 必须是 5"）——这类需求会被丢进 `unsupported`，
  后续可加一层派生约束（转成对 L、D 的等式）。

---

## 十、对话入口（LLM 工具调用）

> 只有一种模式：LLM 解析用户话术，**自己决定调哪个工具**；数值与判定永远由程序算。
> 旧的 JSON 协议模式与 `--no-llm` 离线模式已移除。

```powershell
# 最省事：双击 run_chat_web.bat（自动读 rag\llm_key.txt，起在 8771）
.venv\Scripts\python.exe chat_agent.py                       # 命令行
.venv\Scripts\python.exe web\chat_server.py --port 8771      # 网页
```

**暴露给模型的工具**（OpenAI tools 协议，DeepSeek 支持）：

| 工具 | 作用 | 内部实现 |
|---|---|---|
| `check_parameters` | 只判参数是否矛盾（不采样），返回违反项 + 差值 + 修改建议 | `sample_from_nl.check_direct` + `violation_hints` |
| `run_sampling` | 采 n 个样本 | `sample_from_nl.run`（含自检 → 可行域探测 → 采样） |
| `get_parameter_spec` | 列出可输入参数 | 变量表 |
| `get_last_result` | 查上一批采样结果 | 内存里的 `last` |
| `build_model` | **单模型**：8 个参数必须给全；不全时只返回缺失清单，由 LLM 先调 `run_sampling` | `aircraft.make_params/build_parts/summary` + `geom_guard.judge` |
| `start_modeling` | **批量建模**：逐行读 samples.csv；机身、机架**分开导出**并逐个做 6 项 QC | `aircraft.build_from_csv`（默认建全部，`limit` 仅调试） |
| `run_fea` | **机架静力仿真**：导入机架 STEP，固定中心盘 + 四电机座净力 + 自重，算 `u_max` / `σ_max` | `fea/run_frames_batch.py`（`.venv_fea` + ANSYS MAPDL；默认全部机架） |
| `get_last_model` | 查上次建模结果（成功/失败数、质量范围、产物目录） | 内存里的 `last_model` |
| `run_optimization` | 优化阶段状态 | 返回 `missing` 清单（未接入） |

**标准流程**（用户给出参数后，LLM 必须按这个顺序调工具）：

```
① check_parameters  只判定值本身是否矛盾（13 条约束三态判定，不采样）
     ├─ VIOLATED → 直接报错停下：约束中文名 + 代入值 + 要求 + 差多少 + 1~2 条修改建议
     └─ OK / UNDECIDED → ②
② run_sampling      用户给的参数当定值，其余当变量在上下限内采样（默认 150）
     └─ INFEASIBLE → 报错停下（附失败标签分布与放宽建议）
③ start_modeling    用返回的 CSV 批量建模（默认全部；机身/机架分开导出 + 6 项 QC）
④ run_fea           建模成功后，用户要仿真 → 批量求解机架 u_max / σ_max（默认全部）
④ 例外：8 个参数全给且只要一个模型 → 直接 build_model
```

**定值锁死 GOOD 指标时的降级**（`doe._apply_good_priority`，程序自动执行）：

```
三个指标：L_over_D、arm_w_over_arm_t、Ka_plus_Kc
① 某指标的两个变量都被定值锁死：
   · 锁在稳健带外 → 剔除该判据（否则 GOOD 必空）
   · 锁在稳健带内 → 视为恒真，移出筛选
② 三个指标全部锁死 → status=C：不存在几何 GOOD 子域，
   配额整体让给 FILL（不再空转几千点等回填），并给出明确告警
③ 结果记录在 spec.good_rule（status / free / locked_in / locked_out）
```

**模型 QC（建完立刻做，任一失败 → 该样本剔除）**：

| # | 检查 | 判据 | 失败含义 |
|---|---|---|---|
| 1 | `isNull()` | `True` | 空形体 |
| 2 | `isValid()` | `False` | BRep 拓扑非法 |
| 3 | `Closed()` | 任一 shell 未闭合 | 非闭合壳，求解器无法识别 |
| 4 | 体积 | `< 1e-6 mm³` | 退化实体 |
| 5 | 面面积 | 任一 `< 1e-4 mm²` | 碎面/针尖面，网格易崩 |
| 6 | 自相交 | `BOPAlgo_CheckerSI` 报错 | 零件自穿，判废 |

- 单位 mm，容差固定在 `aircraft.QC_TOL`，全程（建模/质检/干涉）复用。
- 机身、机架**各自独立判定**；任一坏 → 整个样本 `status=rejected`，计入 `manifest.n_rejected`，
  不进入合格清单（STEP 仍保留在目录里便于排查）。
- `manifest.json` 里有 `qc_order`、`qc_tol`、每例 `parts.body.qc` / `parts.frame.qc`。

> 每次建模成功后，程序会自动**只保留最近 5 个运行目录**（`aircraft.prune_runs`，
> 只匹配 `YYYYMMDD-HHMMSS-NN` 命名，不误删 `sample/` 等同级目录）。
> 对话链路与命令行**都**按批次：`--from-csv --out <根目录>` 会在根目录下新建
> `<时间戳>-NN/`，并保留最近 5 个；`--flat` 直接写 `<根目录>`（旧用法，不清理），
> `--keep 0` 关闭清理。

**机架结构仿真（`run_fea`，2026-12 接入）**：

```
工况：固定中心盘（r<50, x∈[x_top,x_bottom]）
载荷：四电机座各施加净力 F_net = T_each − G_motor（T_total = k·m_total·g，k=1.5）
      机架自重：ACEL
材料：PLA E=3500 MPa，ν=0.35，ρ=1.24e-3 g/mm³
单元：SOLID187（机架实体），单 MAPDL 会话循环（每例 clear）
输出：<run_dir>/fea_results.csv + fea_results.json
      （case, u_max_mm, sigma_max_mpa, sigma_root_mpa, nodes, elems, ok, error）
```

- 前置：STEP → Parasolid（SpaceClaim 无头模式，一次性批量）。
- 本机环境里有人设过 `NOLICENSECHECK=true`，它会让 MAPDL 进入 **VERIFICATION 模式**；
  脚本启动时会主动移除该变量，保证用正式 license。
- 150 例约 10~15 分钟（转换 + 求解）；可先 `limit` 试算。
- 失败样本不中断整批，`ok=false` + `error` 写进结果。

**建模工具的两条约定**：

1. **默认建全部样本**（与采样数量一致）。单个样本约 0.8~1.2 s（建两件 + 6 项 QC + 导出），150 个样本约 3 分钟、300 个 STEP。
   `limit` 只用于「先建几个看看」的调试场景。
2. 工具返回的 `files` / `out_dir` / `csv` 必须原样转述，不要自己改写或截断目录（AGENT_GUIDE 里已写成硬规则）。

**为什么不再「补默认值」**（2026-12-01 重构）：

- 建模层（`aircraft.make_params` / `frame_p` / `myring_body_p`）**没有任何默认值**：
  8 个设计变量必须显式给出，缺哪个就抛 `MissingDesignParams`。
- 上下限也**只有一个来源**：采样阶段的 `doe.BOUNDS`（= 第一知识库宽边界）。
  建模模块不再自带区间——曾经自带 `arm_t∈[10,20]`、`n≤2.5`，和采样边界 drift 过，
  导致采样域里的样本建不出来。
- 用户只给几个参数时，这几个当**定值**，其余**直接复用采样阶段入口**
  （`sample_from_nl.run`，与 `run_sampling` 同一个函数），得到 `samples.csv` 后再逐行建模。
  不另写补齐器、不做默认值填补。
- 这样后续「批量有限元 → 代理模型 → 多目标优化」里，定值维可以固定成零宽边界，
  最优解只落在被采样的那几维上——这正是采样的意义。

**一轮的循环**（`chat_agent.turn_agent`）：

```
messages = [system=rule.md, system=工具使用说明, 历史, 用户]
loop ≤ 6 步:
    msg = llm.chat_tools(messages, TOOLS)      # 云端 /chat/completions + tools
    if msg.tool_calls:
        for call: result = 程序执行(call)       # ← 仍然是 Python 在跑
                  messages += [tool 消息(result)]
        continue
    else: 输出 msg.content，结束
```

**工具轨迹**：最终回答末尾会附 `〔工具轨迹〕✓check_parameters → ✓run_sampling → ✓start_modeling → ✓run_fea`，
便于在论文/答辩里展示「模型确实调用了工具」。

**实测（deepseek-chat）**：

```
你> L=300，D=60，建个模型
助手> 已完成：L=300、D=60 通过自检，其余 6 个参数在上下限内采样。
      - 采样：交付 150 个（池内合格率 41.4%）
      - 建模：150 个全部合格（300 个零件：机身 + 机架各 150），质量 291.7~636.1 g，170.9 s
      〔工具轨迹〕✓check_parameters → ✓run_sampling → ✓start_modeling
你> 前段 0.6，尾段 0.3，采 20 个
助手> 这组参数本身违反约束，已停止，未采样：
      - 艏艉占比过大：Ka+Kc = 0.9，要求 ≤ 0.6，超出 0.3
      - 电池舱长度不足：等直段只剩 0.1L，电池舱轴向差 66 mm
      建议：把 a_ratio 降到 0.30 以内、c_ratio 保持 0.20~0.25，使 Ka+Kc 落在 0.45~0.55
      〔工具轨迹〕✗check_parameters
```

**没有 LLM 时**：`chat_agent` 直接报错并提示检查 `rag\llm_key.txt` / `LLM_API_KEY`；
采样入口也不再有「LLM 失败就回退切片采样」的静默降级。
