@echo off
rem run_chat.bat -- start the design assistant from any directory
rem   run_chat.bat                  interactive (normal JSON protocol)
rem   run_chat.bat --tool-calling   agent mode (LLM picks tools itself)
chcp 65001 >nul
cd /d "%~dp0"
set "LLM_PROVIDER=deepseek"
set "LLM_MODEL=deepseek-chat"
set "PYTHONIOENCODING=utf-8"
for /f "usebackq delims=" %%k in ("%~dp0rag\llm_key.txt") do set "LLM_API_KEY=%%k"
"%~dp0.venv\Scripts\python.exe" "%~dp0chat_agent.py" %*
