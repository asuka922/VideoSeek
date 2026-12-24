@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo VideoSeek: install the Python environment first. See README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m tools.showcase --open %*
if errorlevel 1 (
  pause
  exit /b 1
)
