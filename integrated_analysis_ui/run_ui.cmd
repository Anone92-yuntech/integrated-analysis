@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "CORE_PYTHON=%~dp0..\integrated_analysis\.venv\Scripts\python.exe"
if exist "%~dp0..\integrated_app.py" set "CORE_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%CORE_PYTHON%" (
    echo Missing the core .venv. See README.md.
    pause
    exit /b 1
)
"%CORE_PYTHON%" -B -u ui_app.py %*
set "UI_EXIT_CODE=%ERRORLEVEL%"
if not "%UI_EXIT_CODE%"=="0" pause
exit /b %UI_EXIT_CODE%
