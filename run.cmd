@echo off
setlocal
set "ROOT=%~dp0"
if exist "%ROOT%.venv\Scripts\python.exe" (
    set "PY=%ROOT%.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

if /I "%~1"=="--cli" goto :run_cli
if /I "%~1"=="cli" goto :run_cli

"%PY%" "%ROOT%launch_dashboard.py" %*
exit /b %ERRORLEVEL%

:run_cli
shift
set "CLI_ARGS="
:collect_args
if "%~1"=="" goto :exec_cli
set "CLI_ARGS=%CLI_ARGS% %1"
shift
goto :collect_args
:exec_cli
"%PY%" "%ROOT%track_drone.py"%CLI_ARGS%
exit /b %ERRORLEVEL%
