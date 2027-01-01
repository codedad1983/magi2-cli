@echo off
rem Double-click: installs or updates the MAGI-2 nodes and downloads the weights. Works from any folder, without admin rights.
setlocal disabledelayedexpansion
chcp 65001 >nul
set "PY="
set "AT="
rem ComfyUI portable: this file lies in it, in the nodes, or beside it
for %%P in ("%~dp0python_embeded\python.exe" "%~dp0..\python_embeded\python.exe" "%~dp0..\..\..\python_embeded\python.exe" "%~dp0..\..\.venv\Scripts\python.exe" "%~dp0..\..\venv\Scripts\python.exe" "%~dp0ComfyUI_windows_portable\python_embeded\python.exe") do if not defined PY if exist "%%~fP" set "PY=%%~fP"
rem ComfyUI Desktop notes its folder
if not defined PY for /f "usebackq delims=" %%B in (`powershell -NoProfile -Command "[Console]::OutputEncoding=[Text.Encoding]::UTF8; try { (Get-Content -Raw -Encoding UTF8 (Join-Path $env:APPDATA 'ComfyUI\config.json') | ConvertFrom-Json).basePath } catch {}"`) do if exist "%%B\.venv\Scripts\python.exe" set "PY=%%B\.venv\Scripts\python.exe"
rem The usual folders
if not defined PY for %%D in ("%USERPROFILE%" "%USERPROFILE%\Desktop" "%USERPROFILE%\Documents" "%USERPROFILE%\Downloads" C: D: E: F: G:) do for %%N in ("ComfyUI_windows_portable\python_embeded" "ComfyUI\python_embeded" "AI\ComfyUI_windows_portable\python_embeded" "ComfyUI\.venv\Scripts" "ComfyUI\venv\Scripts") do if not defined PY if exist "%%~D\%%~N\python.exe" set "PY=%%~D\%%~N\python.exe"
if defined PY goto found
py -3 -c "" >nul 2>nul && set "PY=py"
if defined PY goto found
python -c "" >nul 2>nul && set "PY=python"
if defined PY goto found
echo ComfyUI was not found. Drag its folder into this window and press Enter.
set /p "AT=> "
if not defined AT goto none
set "AT=%AT:"=%"
if exist "%AT%\python_embeded\python.exe" set "PY=%AT%\python_embeded\python.exe"
if defined PY goto found
for %%P in ("%AT%\.venv\Scripts" "%AT%\venv\Scripts" "%AT%\env\Scripts" "%AT%\ComfyUI\.venv\Scripts" "%AT%\ComfyUI\venv\Scripts") do if not defined PY if exist "%%~P\python.exe" set "PY=%%~P\python.exe"
if defined PY goto found
if exist "%AT%\..\python_embeded\python.exe" set "PY=%AT%\..\python_embeded\python.exe"
if defined PY goto found
:none
echo No Python there. Install ComfyUI first: https://www.comfy.org/download
pause
exit /b 1
:found
set "RUN=%~dp0installer.py"
rem Only ours, in the nodes: beside a file in Downloads, another program's installer.py may lie
if exist "%RUN%" if exist "%~dp0engine\report.py" goto run
set "RUN=%TEMP%\magi2_installer.py"
rem A bare name for curl: a user name with letters of another language can break its path
pushd "%TEMP%"
curl.exe -fsSL -o magi2_installer.py https://raw.githubusercontent.com/mamad8c/ComfyUI-MAGI2-Mamad/main/installer.py && popd && goto run
echo GitHub does not answer. Try again later.
pause
exit /b 1
:run
rem Each in one line: an update may replace this file while it runs. The dot: after D:\ the quote would not end
if defined AT ("%PY%" -s "%RUN%" --comfyui "%AT%\." %* & pause & exit /b)
"%PY%" -s "%RUN%" %* & pause & exit /b
