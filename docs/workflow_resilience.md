# 工作流异常恢复（把这次的人工操作固化）

## 1. 总入口

```powershell
.venv\Scripts\python.exe workflow\engine.py --fixed L=300,D=60 --n 240
```

或对话里说“完整跑一遍”，LLM 调 `run_workflow`。

引擎产物：

```
out/workflow/<timestamp>/
├─ state.json                每阶段状态/错误
├─ sample/samples.csv
├─ runs/<建模批次>/
├─ registry_r1/              自动合并 registry
├─ surrogate_r1/             训练模型
├─ optimization_r1/
└─ validation_r1/
```

## 2. 这次浮现的问题 → 固定策略

| 问题 | 引擎里的处理 |
|---|---|
| LLM 解析卡住 | `chat_agent` 调用 `chat_tools(timeout=90)` 重试 2 次；仍失败自动降级到确定性 `workflow.engine` |
| FEA 部分失败 | `run_frames_batch` 非零退出也读取 `fea_results.json`；`n_ok>0` 就继续 Cd/训练 |
| 非零退出导致 Cd 中断 | FEA、Cd、训练分开调用，不再用 `&&` 串联 |
| 新批次只训练最新数据 | `train()` 自动把最近 registry + 新批次合并 |
| 局部 u 样本不足 | `--local-u-min 12`；仍不够自动降到 8 重训 |
| 验证 >15% | 自动把验证批次并入下一轮 registry，重训 + 重优化，最多 2 轮 |
| 命令链/阶段中断 | 每阶段写 `state.json`；支持按阶段排查 |
| MAPDL 长路径 | 验证批次放 `out/wf_val_*` 短目录 |

## 3. 关键代码

- `workflow/engine.py`：`sample → model → fea → cd → train → optimize → validate`；
- `workflow/engine.py::train`：自动 `registry.py --batch <prev_registry> <new_batch> ...`；
- `workflow/engine.py::validate`：预测 vs FEA，按 `u≤15%`、`mass≤10%` 判定；
- `chat_agent.py::run_workflow`：LLM 工具入口；
- `chat_agent.py` LLM 超时降级 + 正则兜底；
- `surrogate/train_surrogate.py --local-u-min`：局部样本阈值可配。

## 4. 验收

- `u_error_accept=15%`，mass `<10%`；
- 验证失败自动回填，不再需要人工合并数据；
- FEA 部分失败不会中断整个流程；
- LLM 超时不会卡死，直接走确定性引擎。

## 5. 注意

- 回填循环最多 2 轮，避免无限跑；
- Cd 仍是经验公式 provisional；
- 全量 240 的 FEA 约 15 分钟、训练约 10–30 分钟，引擎是长任务，建议后台运行。
