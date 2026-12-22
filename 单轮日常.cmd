@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "LOCAL_ROOT=%CD%"
if not "%~1"=="" if /i not "%~1"=="--dry-run" exit /b 2
if not exist ".venv\Scripts\python.exe" (
  for /f "delims=" %%G in ('git rev-parse --path-format^=absolute --git-common-dir') do set "LOCAL_ROOT=%%G\.."
)
if not exist "%LOCAL_ROOT%\.venv\Scripts\python.exe" goto missing
if not exist "%LOCAL_ROOT%\config.toml" goto missing
echo AutoCOC - one round, one regular search, up to 1800 gold. No cloud advice.
"%LOCAL_ROOT%\.venv\Scripts\python.exe" -m autococ.cli run --daily-once --single-search --config "%LOCAL_ROOT%\config.toml" %1
set "RESULT=%ERRORLEVEL%"
if /i not "%~1"=="--dry-run" pause
exit /b %RESULT%
:missing
echo Local environment or configuration missing. See README.md.
pause
exit /b 1
