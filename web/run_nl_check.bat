@echo off
chcp 65001 >nul
cd /d %~dp0..
set /p LLM_API_KEY=<rag\llm_key.txt
set LLM_PROVIDER=deepseek
set LLM_MODEL=deepseek-chat
start "" http://127.0.0.1:8770/
echo [nl_check] 浏览器会自动打开 http://127.0.0.1:8770/ ，关闭本窗口即停止服务
.venv\Scripts\python.exe web\nl_check.py --port 8770
pause
