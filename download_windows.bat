@echo off
rem Double-click: downloads the files of MAGI-2 into ComfyUI. It goes on where it stopped.
setlocal disabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0..\.."
set "PY=%~dp0..\..\..\python_embeded\python.exe"
if not exist "%PY%" set "PY=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\..\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -s "%~dp0download.py" %*
pause
