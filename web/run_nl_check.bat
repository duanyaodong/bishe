@echo off
rem run_nl_check.bat -- open the parameter self-check page (port 8770)
chcp 65001 >nul
cd /d "%~dp0.."
set "LLM_PROVIDER=deepseek"
set "LLM_MODEL=deepseek-chat"
set "PYTHONIOENCODING=utf-8"
for /f "usebackq delims=" %%k in ("%~dp0..\rag\llm_key.txt") do set "LLM_API_KEY=%%k"
start "" http://127.0.0.1:8770/
"%~dp0..\.venv\Scripts\python.exe" "%~dp0nl_check.py" --port 8770
