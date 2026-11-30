# Git 版本约定（本项目）

> 目标：**每次「代码大型修改」后上传一个新版本**，且任何时候都能回到一个可运行的状态。

## 一、什么算「大型修改」

| 类型 | 例子 | 版本号 |
|---|---|---|
| **大型修改**（新阶段 / 架构变动 / 一批实验定稿） | 采样阶段定稿、接入建模阶段、换 LLM 后端、四组消融跑完 | `v0.x.0`（minor +1） |
| 小修（bug、文案、参数） | 修 CSV 浮点误差、补文档、改一个阈值 | `v0.x.y`（patch +1，可不打标签） |
| 实验性分支 | 试一个新指标、临时脚本 | 提交到 `main` 但不打标签 |

**判断标准**：如果这次的改动「改变了别人复现结果的方式」，就算大型修改。

## 二、一条命令发布

```powershell
cd D:\vscodeProject\crm

# 小型改动（只提交，不打标签）
tools\git_sync.ps1 -Message "fix: CSV 浮点误差导致 a+b+c!=L 报警"

# 大型修改（提交 + 打标签 + 推送）
tools\git_sync.ps1 -Message "feat(sampling): 采样阶段定稿，四组消融 15 次" -Tag v0.2.0

# 只想本地提交、先不推
tools\git_sync.ps1 -Message "wip: 聊天入口草稿" -NoPush
```

脚本会：`git add -A` → 显示待提交文件 → 拦密钥 → `commit` →（可选）`tag` → `push`。

## 三、首次配置远程仓库（只做一次）

1. 在 GitHub 建一个**空仓库**（不要勾 Initialize with README）；
2. 执行：

```powershell
cd D:\vscodeProject\crm
git remote add origin https://github.com/<你的账号>/<仓库名>.git
git branch -M main
tools\git_sync.ps1 -Message "chore: 初始化仓库" -Tag v0.1.0
```

认证二选一：
- **HTTPS + PAT**：GitHub → Settings → Developer settings → Personal access tokens（勾 `repo`），
  推送时用户名填账号、密码填 token；
- **SSH**：`ssh-keygen -t ed25519` → 把 `~/.ssh/id_ed25519.pub` 加到 GitHub → `git remote set-url origin git@github.com:...`。

## 四、不进库的东西（`.gitignore` 已配）

| 类别 | 理由 |
|---|---|
| `out/` | 运行产物（几百 MB），可由命令重跑 |
| `.venv/`、`.venv_fea/` | 虚拟环境 1GB+ |
| `*.db/*.rst/*.esav/*.full/*.anf/*.stl/*.step/...` | 求解器与 CAD 大文件 |
| **`rag/llm_key.txt`** | 密钥，绝不入库 |
| `*.pdf` | 文献 PDF |

## 五、提交信息写法（建议）

```
<类型>(<模块>): <一句话>
类型：feat / fix / docs / refactor / exp（实验）/ chore
例：
  feat(sampling): 加入三区配额与 maximin 选点
  exp(experiment3): 云端 10 次，Φp 双口径
  fix(nl): 越界不再判错，只提示
```

## 六、回退与对比

```powershell
git log --oneline --decorate -10     # 看历史与标签
git diff v0.1.0 v0.2.0 --stat        # 两版差了什么
git checkout v0.1.0 -- <文件>        # 只回退某个文件
git reset --hard v0.1.0              # 整体回到某版（危险，先 commit）
```
