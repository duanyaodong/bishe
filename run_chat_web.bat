@echo off
rem run_chat_web.bat -- web chat with the API key loaded (tool-calling by default)
rem   run_chat_web.bat               -> http://127.0.0.1:8771/
rem   run_chat_web.bat --port 8772   -> http://127.0.0.1:8772/
rem   keep this window open; close it or press Ctrl+C to stop the server
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PORT=8771"
if /I "%~1"=="--port" set "PORT=%~2"

set "LLM_PROVIDER=deepseek"
set "LLM_MODEL=deepseek-chat"
set "PYTHONIOENCODING=utf-8"
for /f "usebackq delims=" %%k in ("%~dp0rag\llm_key.txt") do set "LLM_API_KEY=%%k"

echo.
echo   Web chat:  http://127.0.0.1:%PORT%/
echo   Keep this window open; close it or press Ctrl+C to stop.
echo.
"%~dp0.venv\Scripts\python.exe" "%~dp0web\chat_server.py" --port %PORT% --tool-calling %*
endlocal
