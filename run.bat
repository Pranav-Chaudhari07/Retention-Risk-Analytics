@echo off
title CustomerGuard - Retention Risk Analytics
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    echo Please create it first:
    echo     python -m venv .venv
    echo     .\.venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo ============================================================
echo   Starting CustomerGuard - Retention Risk Analytics
echo   URL: http://127.0.0.1:8000
echo   Please wait ~5 seconds while the ML model loads...
echo   Press Ctrl+C or close this window to stop the server.
echo ============================================================
echo.

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo [INFO] CustomerGuard is already running on port 8000. Opening browser...
    start "" "http://127.0.0.1:8000"
    pause
    exit /b 0
)

start "" cmd /c "timeout /t 5 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000

pause
