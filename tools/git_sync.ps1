<#
.SYNOPSIS
    一条命令完成「暂存 → 提交 → （可选打标签）→ 推送」。
.DESCRIPTION
    用于「每次代码大型修改后上传新版本」。
    - 自动跳过 .gitignore 里的东西（out/、虚拟环境、求解器大文件、密钥）
    - 提交前会显示将要提交的文件数，避免误提交
    - 没配 remote 时只做本地提交并提示怎么配
.EXAMPLE
    tools\git_sync.ps1 -Message "采样阶段定稿：四组消融 15 次" -Tag v0.2.0
.EXAMPLE
    tools\git_sync.ps1 -Message "修 bug：CSV 浮点误差" -NoPush
#>
param(
    [Parameter(Mandatory = $true)][string]$Message,
    [string]$Tag = "",
    [switch]$NoPush
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

if (-not (Test-Path (Join-Path $repo ".git"))) {
    Write-Error "当前目录不是 git 仓库：$repo"
}

# 1) 暂存
git add -A
$files = git diff --cached --name-only
if (-not $files) {
    Write-Host "[skip] 没有需要提交的改动。" -ForegroundColor Yellow
    exit 0
}
$n = ($files | Measure-Object).Count
Write-Host "[stage] 待提交文件 $n 个：" -ForegroundColor Cyan
$files | Select-Object -First 15 | ForEach-Object { Write-Host "   $_" }
if ($n -gt 15) { Write-Host "   ... 其余 $($n - 15) 个" }

# 2) 保护：敏感文件不准进库
$bad = $files | Select-String -Pattern 'llm_key\.txt$|\.pem$|\.key$' 
if ($bad) {
    Write-Host "[abort] 检测到疑似密钥文件，已中止：$bad" -ForegroundColor Red
    Write-Host "        请把它加进 .gitignore 并 git rm --cached" -ForegroundColor Red
    exit 1
}

# 3) 提交
git commit -m $Message | Out-Host
if ($LASTEXITCODE -ne 0) { Write-Error "提交失败"; exit 1 }
$short = git rev-parse --short HEAD
Write-Host "[commit] $short  $Message" -ForegroundColor Green

# 4) 标签（大型修改才打）
if ($Tag) {
    git tag -a $Tag -m $Message
    if ($LASTEXITCODE -eq 0) { Write-Host "[tag] $Tag" -ForegroundColor Green }
}

# 5) 推送
$remote = git remote
if (-not $remote) {
    Write-Host "[warn] 还没有配置远程仓库，仅完成本地提交。" -ForegroundColor Yellow
    Write-Host "       配置一次即可：" -ForegroundColor Yellow
    Write-Host "         git remote add origin https://github.com/<你>/<仓库>.git"
    Write-Host "         git push -u origin main"
    exit 0
}
if ($NoPush) {
    Write-Host "[skip] 按参数跳过推送（本地已提交）。" -ForegroundColor Yellow
    exit 0
}
$branch = git rev-parse --abbrev-ref HEAD
git push -u origin $branch | Out-Host
if ($Tag) { git push origin $Tag | Out-Host }
Write-Host "[push] origin/$branch 完成" -ForegroundColor Green
