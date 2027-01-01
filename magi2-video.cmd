@echo off
setlocal
set "MAGI2_ROOT=%~dp0"
if exist "%MAGI2_ROOT%python\python.exe" (
  "%MAGI2_ROOT%python\python.exe" "%MAGI2_ROOT%cli_alisson.py" %*
) else (
  echo Project Python was not found at %MAGI2_ROOT%python\python.exe
  exit /b 9009
)
