@echo off
setlocal
title Flight Prediction System

set "ROOT_DIR=%~dp0"
set "FRONTEND_DIR=%ROOT_DIR%Flight Frontend\Flight Frontend\flight-prediction-system"
set "PYTHON_EXE=C:\Users\subha\AppData\Local\Python\bin\python3.12.exe"

if not exist "%PYTHON_EXE%" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python executable not found: "%PYTHON_EXE%"
        pause
        exit /b 1
    )
    set "PYTHON_EXE=python"
)

if not exist "%ROOT_DIR%app_artifacts.pkl" (
    echo Generating app_artifacts.pkl from flights_cleaned.parquet...
    pushd "%ROOT_DIR%"
    "%PYTHON_EXE%" prepare_artifacts.py
    popd
    if errorlevel 1 (
        echo [ERROR] Failed to prepare backend artifacts.
        pause
        exit /b 1
    )
)

if not exist "%FRONTEND_DIR%\package.json" (
    echo [ERROR] Frontend directory not found:
    echo "%FRONTEND_DIR%"
    pause
    exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js / npm is not installed or not in PATH.
    echo Please install Node.js from https://nodejs.org/ and try again.
    pause
    exit /b 1
)

echo Starting FastAPI backend on http://127.0.0.1:8000 ...
start "FlightIQ FastAPI Backend" /D "%ROOT_DIR%" cmd /k ""%PYTHON_EXE%" -m uvicorn app:app --host 127.0.0.1 --port 8000"

cd /d "%FRONTEND_DIR%"

if not exist "node_modules" (
    echo Installing frontend dependencies...
    call npm install
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

echo Starting Flight Prediction System frontend (http://localhost:5173)...
echo Press Ctrl+C to stop the frontend server.
echo.

call npm run dev -- --open

if errorlevel 1 (
    echo.
    echo [ERROR] Server exited with an error.
    pause
)

endlocal
