@echo off
setlocal
set "WHITEBOX_EXE=%~dp0发布\白模复刻\白模复刻.exe"
if exist "%WHITEBOX_EXE%" (
    start "" "%WHITEBOX_EXE%"
    exit /b
)
set "WHITEBOX_PYTHON=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%WHITEBOX_PYTHON%" (
    echo Python environment is missing. See README.md for setup.
    pause
    exit /b 1
)
start "" /D "%~dp0." "%WHITEBOX_PYTHON%" "%~dp0guided_app.py"
