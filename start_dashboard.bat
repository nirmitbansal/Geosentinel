@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [GeoSentinel] Virtual environment not found at .venv\Scripts\python.exe
  echo Run: python -m venv .venv
  echo Then: .venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
  pause
  exit /b 1
)

echo Starting GeoSentinel Ship-Spotter on http://127.0.0.1:8002 ...
".venv\Scripts\python.exe" -m uvicorn backend.server:app --host 127.0.0.1 --port 8002
