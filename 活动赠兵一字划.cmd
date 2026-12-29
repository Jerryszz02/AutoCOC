@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONPATH=%CD%\src"
set "LOCAL_ROOT=%CD%"
set "MODE="
if not "%~2"=="" exit /b 2
if /i "%~1"=="--dry-run" set "MODE=--dry-run"
if /i "%~1"=="--preflight" set "MODE=--preflight"
if not "%~1"=="" if not defined MODE exit /b 2
if not exist ".venv\Scripts\python.exe" (
  for /f "delims=" %%G in ('git rev-parse --path-format^=absolute --git-common-dir') do set "LOCAL_ROOT=%%G\.."
)
if not exist "%LOCAL_ROOT%\.venv\Scripts\python.exe" goto missing
if not exist "%LOCAL_ROOT%\config.toml" goto missing
echo AutoCOC - bonus troops only. One search, up to 1800 gold. No cloud advice.
"%LOCAL_ROOT%\.venv\Scripts\python.exe" -m autococ.cli run --config "%LOCAL_ROOT%\config.toml" --routine routine.event-line.toml --once %MODE%
set "RESULT=%ERRORLEVEL%"
if not defined MODE pause
exit /b %RESULT%
:missing
echo Local environment or configuration missing. See README.md.
if not defined MODE pause
exit /b 1
