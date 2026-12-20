@echo off
REM ==========================================================================
REM  Employee Knowledge Assistant - one-click launcher for Windows.
REM  Double-click this file. The first run installs everything automatically
REM  (Python if missing, packages, Ollama + model, document index), then the
REM  app opens in your browser. Later runs start in a few seconds.
REM ==========================================================================
setlocal
cd /d "%~dp0"
title Employee Knowledge Assistant

set "PY="
REM Prefer the Python launcher with a supported version (3.10 - 3.13).
for %%V in (3.12 3.11 3.13 3.10) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
REM Otherwise "python" on PATH, if its version is supported.
if not defined PY (
    python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY=python"
)
REM Otherwise a per-user Python 3.12 installed earlier by this script.
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""

REM Still nothing: install Python 3.12 for the current user with winget.
if not defined PY (
    echo Python 3.10-3.13 was not found. Installing Python 3.12 with winget...
    winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
)
if not defined PY (
    echo.
    echo Could not find or install Python automatically.
    echo Please install Python 3.12 from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^)
    echo and double-click run.bat again.
    pause
    exit /b 1
)

%PY% run.py %*
if errorlevel 1 (
    echo.
    echo The launcher stopped with an error - see the messages above.
    pause
)
endlocal
