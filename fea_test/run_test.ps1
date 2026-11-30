# 清理残留 MAPDL 实例后运行 PyMAPDL 验证脚本
Get-Process | Where-Object { $_.ProcessName -match '^(ansyscl|MAPDL|MAPDL252|ANSYS|ANSYS252)' } |
    Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
Remove-Item "D:\vscodeProject\crm\fea_test\pymapdl_run" -Recurse -Force -ErrorAction SilentlyContinue
$env:PYTHONIOENCODING = "utf-8"
$vpy = "D:\vscodeProject\crm\.venv_fea\Scripts\python.exe"
& $vpy "D:\vscodeProject\crm\fea_test\test_pymapdl.py" 2>&1
