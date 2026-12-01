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

# 完全离线（规则兜底解析 + 模板报错）
.venv\Scripts\python.exe sample_from_nl.py --no-llm --text "L=230, arm_t=6"
```

产物：`<out>/result.json`、`<out>/samples.csv`（8 变量 + margin + zone）。

### 6.1 网页实时反馈（推荐演示用）

```powershell
# 方式 A：双击
web\run_nl_check.bat

# 方式 B：命令行
$env:LLM_API_KEY = (Get-Content rag\llm_key.txt -Raw).Trim()
.venv\Scripts\python.exe web\nl_check.py --port 8770
# 浏览器打开 http://127.0.0.1:8770/
```

页面行为：

- **打字即反馈**：输入框每次停顿 350 ms，前端把文本 POST 到 `/api/check`（`mode=rule`），
  用正则解析（不联网、毫秒级），右侧 13 条约束立刻显示红/绿/灰；
- **🟢 绿**：给定值之间不矛盾（或该约束只凭给定值就满足）；
  **🔴 红**：给定值本身违反该约束（附代入表达式与要求值）；
  **⚪ 灰**：这条约束还要看其余变量（显示公式，不下结论）；
- **「用云端 LLM 重解析」**：对模糊自然语言（如"臂厚不要超过 7"、"能装 6S 电池"）走 `/api/check?mode=llm`，
  2~5 s 返回，解析结果与红绿灯同步刷新；
- **越界只提示不判错**：如 `Ka=0.6` 显示"提示（不判错）：超出允许范围 [0.15,0.3]"，但红绿灯取决于约束；
- 支持 URL 预填：`http://127.0.0.1:8770/#前段长度比例系数 0.6，尾段 0.3`。

接口：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 单页（内联 HTML/CSS/JS，无外部依赖） |
| GET | `/api/schema` | 变量表与示例短语 |
| POST | `/api/check` | `{text, mode:"rule"\|"llm"}` → 13 条约束三态 + 消息 |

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
   ├─ doe.validate_spec：权重带 / RISK 上界 / 体积强制 3%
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

- `parse_rule_based` 只认「变量名 + 数字」，**不理解"不要太大"这类模糊表述**（要靠 LLM）；
- 可行性探测是**采样证明**：20000 点全失败 ⇒ *很可能*矛盾，但不构成数学证明
  （对本题几何约束够用；若要严格，可对 13 条约束做区间算术）；
- LLM 解释文案可能引用 `share` 数字，属于"程序给证据、模型组织语言"，**数字以后者为准**；
- 暂不支持"用户要求某个派生量"（如"L/D 必须是 5"）——这类需求会被丢进 `unsupported`，
  后续可加一层派生约束（转成对 L、D 的等式）。

---

## 十、统一对话入口（采样 / 建模 / 优化）

> 用户随便说，不设格式限制；LLM 只负责「听懂 + 填参数」，判定与执行永远由程序完成。

**命令行**

```powershell
.venv\Scripts\python.exe chat_agent.py            # 交互
.venv\Scripts\python.exe chat_agent.py --no-llm   # 离线（正则兜底）
```

**网页聊天窗口**

> 最省事：双击 `run_chat_web.bat`（自动读 `rag\llm_key.txt`、默认 `--tool-calling`、起在 8771）。
> 想换端口：`run_chat_web.bat --port 8772`。

```powershell
$env:LLM_API_KEY = (Get-Content rag\llm_key.txt -Raw).Trim()
.venv\Scripts\python.exe web\chat_server.py --port 8771
# 打开 http://127.0.0.1:8771/
```

**每轮协议**：LLM 输出 `{"action": reply|sample|model|optimize, "text": ..., "fixed": ..., "ranges": ..., "n_samples": ..., "reset": ...}`，
程序按 action 分发：

| action | 程序做什么 |
|---|---|
| `reply` | 直接回显；若问「有哪些参数」则附参数表 |
| `check` | 只做定值自检（13 条约束三态判定，不采样），返回违反项、代入值、要求、差多少、修改建议 |
| `sample` | 合并参数 → `sample_from_nl.run(pipeline="main")`（收缩域+三区配额）→ 回显交付数 / 池内合格率 / margin / 分区 / CSV |
| `model` | 8 个参数给全 → 建**单个**模型；只给一部分 → 这几个当定值，其余在上下限内**采样补齐**后建模（默认 5 个），不补默认值 |
| `optimize` | 报「未接入」+ 前置条件（需要有限元产出的 mass/u/σ） |

**状态记忆**：参数跨轮累积（「把轴距改成 260，再跑一次」可直接接上）；说「清空/重新开始」或 `/reset` 重置。
**失败反馈**：参数矛盾时回显违反的约束 + 程序算出的修改建议 + 当前参数快照。

---

## 十一、智能体模式（tool calling）

> 加 `--tool-calling`，主流程从「一次 JSON 协议」变成「LLM 自己决定调哪个脚本、调几次」。

```powershell
# 命令行
.venv\Scripts\python.exe chat_agent.py --tool-calling
# 网页
.venv\Scripts\python.exe web\chat_server.py --port 8771 --tool-calling
```

**暴露给模型的工具**（OpenAI tools 协议，DeepSeek 支持）：

| 工具 | 作用 | 内部实现 |
|---|---|---|
| `check_parameters` | 只判参数是否矛盾（不采样），返回违反项 + 差值 + 修改建议 | `sample_from_nl.check_direct` + `violation_hints` |
| `run_sampling` | 采 n 个样本 | `sample_from_nl.run`（含自检 → 可行域探测 → 采样） |
| `get_parameter_spec` | 列出可输入参数 | 变量表 |
| `get_last_result` | 查上一批采样结果 | 内存里的 `last` |
| `build_model` | **单模型**：8 个参数必须给全；不全时只返回缺失清单，由 LLM 先调 `run_sampling` | `aircraft.make_params/build_parts/summary` + `geom_guard.judge` |
| `start_modeling` | **批量建模**：逐行读 samples.csv，每行用自己的 L/D/wheelbase | `aircraft.build_from_csv`（默认只建前 5 个，上限 200，可全量 150） |
| `get_last_model` | 查上次建模结果（成功/失败数、质量范围、产物目录） | 内存里的 `last_model` |
| `run_optimization` | 优化阶段状态 | 返回 `missing` 清单（未接入） |

**建模工具的两条约定**（避免对话里等太久 / 说错路径）：

1. **单模型 ~3~6 s，批量每个 ~1~4 s**：所以 `start_modeling` 默认只建 5 个，用户明确说「全量/都建」才放大 `limit`（上限 200）。
2. 工具返回的 `files` / `out_dir` / `csv` 必须原样转述，不要自己改写或截断目录（AGENT_GUIDE 里已写成硬规则）。

**为什么不再「补默认值」**（2026-12-01 重构）：

- 建模层（`aircraft.make_params` / `frame_p` / `myring_body_p`）**没有任何默认值**：
  8 个设计变量必须显式给出，缺哪个就抛 `MissingDesignParams`。
- 上下限也**只有一个来源**：采样阶段的 `doe.BOUNDS`（= 第一知识库宽边界）。
  建模模块不再自带区间——曾经自带 `arm_t∈[10,20]`、`n≤2.5`，和采样边界 drift 过，
  导致采样域里的样本建不出来。
- 用户只给几个参数时，这几个当**定值**，其余**直接复用采样阶段入口**
  （`sample_from_nl.run`，与 `run_sampling` 同一个函数：G4 主流程；没有 LLM 时
  自动回退到切片采样），得到 `samples.csv` 后再用 `start_modeling` 逐行建模。
  不另写补齐器、不做默认值填补。
- 这样后续「批量有限元 → 代理模型 → 多目标优化」里，定值维可以固定成零宽边界，
  最优解只落在被采样的那几维上——这正是采样的意义。

**标准流程**（用户给出参数后，LLM 必须按这个顺序调工具）：

```
① check_parameters  只判定值本身是否矛盾（13 条约束三态判定，不采样）
     ├─ VIOLATED → 直接报错停下：约束中文名 + 代入值 + 要求 + 差多少 + 1~2 条修改建议
     └─ OK / UNDECIDED → ②
② run_sampling      用户给的参数当定值，其余当变量在上下限内采样（默认 150）
     └─ INFEASIBLE → 报错停下（附失败标签分布与放宽建议）
③ start_modeling    用返回的 CSV 批量建模（默认前 5 个）
④ 例外：8 个参数全给且只要一个模型 → 直接 build_model
```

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

**与旧模式的关系**：工具内部调用的仍是同一套校验与采样代码，所以「模型自主」只影响**调用时机**，不影响**判定正确性**；最终回答末尾会附 `〔工具轨迹〕✓run_sampling → ✗check_parameters`，便于在论文/答辩里展示"模型确实调用了工具"。

**实测（deepseek-chat）**：

```
你> 轴距 250，臂厚 6，臂宽不超过 20，采 30 个
助手> 采样完成：交付 30 个（判定 55，池内合格率 54.5%）… GOOD 区 0 个，原因：宽厚比只能 2.5~3.33
      〔工具轨迹〕✓run_sampling
你> 前段 0.6，尾段 0.3 行不行
助手> 不行，2 条约束被违反：KA_KC_TOO_LARGE（0.9 > 0.6）、BATT_AXIAL…
      〔工具轨迹〕✗check_parameters
你> L=300，D=60，轴距 250，臂厚 12，帮我建个模型
助手> 模型已生成，13 条几何约束全部通过（PASS）。
      - 实际参数：L=300、D=60、轴距=250、arm_t=12；未指定的参数用默认值补齐：Ka=0.225、Kc=0.175、n=2.0、arm_w=21
      - 质量 444.69 g，包围盒 300 × 204.78 × 204.78 mm
      - 注意：最紧的约束是 KA_KC_TOO_SMALL（Ka+Kc=0.40，刚好达到下限），margin=0
      〔工具轨迹〕✓build_model
你> 轴距 250，臂厚 6，采 15 个
      〔工具轨迹〕✓run_sampling
你> 把上一批样本建 3 个
助手> 建模完成：成功 3 / 失败 0，质量范围 637.2 ~ 853.5 g
      〔工具轨迹〕✓start_modeling
```

**离线兜底**（`--no-llm`）走同一套 `_plan_rule`，用正则识别参数与「建 N 个」，不联网也能建模：

```powershell
.venv\Scripts\python.exe chat_agent.py --no-llm --script "L=300，D=60，轴距 250，臂厚 12，建个模型"
```
