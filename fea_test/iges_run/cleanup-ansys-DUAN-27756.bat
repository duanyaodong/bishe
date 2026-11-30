@echo off
set LOCALHOST=%COMPUTERNAME%
if /i "%LOCALHOST%"=="DUAN" (taskkill /f /pid 17416)
if /i "%LOCALHOST%"=="DUAN" (taskkill /f /pid 27756)

del /F cleanup-ansys-DUAN-27756.bat
