@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title llamacpp-autotune

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

echo.
echo  ============================================================
echo   llamacpp-autotune
echo   find the fastest llama.cpp server for your hardware
echo  ============================================================
echo.

if not exist "autotune.py" (
  echo  [ERROR] autotune.py was not found next to this file.
  echo  Keep this .bat inside the llamacpp-autotune folder.
  echo.
  pause
  exit /b 1
)

set "PY="
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo  [ERROR] Python 3.9 or newer was not found.
  echo.
  echo  Install Python from https://www.python.org/downloads/
  echo  or run:  winget install -e --id Python.Python.3.12
  echo  Then double-click AUTOTUNE.bat again.
  echo.
  pause
  exit /b 1
)

echo  Python:
%PY% --version
echo.
%PY% autotune.py %*
set "RC=%errorlevel%"
echo.
if not "%RC%"=="0" (
  echo  [ERROR] autotune exited with code %RC%.
  echo.
)
if not defined AUTOTUNE_NO_PAUSE pause
endlocal & exit /b %RC%
