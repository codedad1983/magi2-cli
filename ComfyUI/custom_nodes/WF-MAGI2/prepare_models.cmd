@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "MGPY="
for %%I in ("%~dp0..\..\.venv\Scripts\python.exe" "%~dp0..\..\venv\Scripts\python.exe" "%~dp0..\..\..\python_embeded\python.exe" "%~dp0..\..\..\python\python.exe" "%~dp0..\..\..\.venv\Scripts\python.exe") do if not defined MGPY if exist "%%~fI" set "MGPY=%%~fI"
if not defined MGPY (
  echo No matching ComfyUI Python found. Please see README.md.
  if "%~1"=="" pause
  exit /b 1
)
if /i "%~1"=="--check" (
  "%MGPY%" -B -I -X utf8 "%~dp0fetch_wheels.py" --check
  if errorlevel 1 exit /b 1
  exit /b 0
)
if not exist "%~dp0..\..\main.py" (
  echo Please place WF-MAGI2 under ComfyUI\custom_nodes first.
  pause
  exit /b 1
)
"%MGPY%" -B -I -X utf8 "%~dp0download.py" --setup
if errorlevel 1 (
  echo Please review the message above and README.md.
  pause
  exit /b 1
)
pause
exit /b 0
