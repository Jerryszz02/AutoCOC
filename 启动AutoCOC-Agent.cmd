@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "LOCAL_ROOT=%CD%"
if not exist ".venv\Scripts\pythonw.exe" (
  for /f "delims=" %%G in ('git rev-parse --path-format^=absolute --git-common-dir') do set "LOCAL_ROOT=%%G\.."
)
if not exist "%LOCAL_ROOT%\.venv\Scripts\pythonw.exe" (
  echo Python environment missing. See README.md for setup.
  pause
  exit /b 1
)
start "" "%LOCAL_ROOT%\.venv\Scripts\pythonw.exe" -m autococ.agent.desktop --config "%LOCAL_ROOT%\config.toml"
