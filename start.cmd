@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -c "import requests; assert requests.get('http://127.0.0.1:8732/api/videos',timeout=2).ok" >nul 2>&1
if not errorlevel 1 (
  start "" http://127.0.0.1:8732/
  exit /b
)
echo VideoSeek: http://127.0.0.1:8732/
start "" /b ".venv\Scripts\python.exe" -c "import time,webbrowser; time.sleep(5); webbrowser.open('http://127.0.0.1:8732/')"
".venv\Scripts\python.exe" -X utf8 -m uvicorn videoseek.app:app --host 127.0.0.1 --port 8732
if errorlevel 1 pause
