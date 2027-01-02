@echo off
setlocal
set "ROOT=%~dp0.."
set "G3_LOCAL=%ROOT%\G3_LiveView\Goggle 3 LiveView.exe"

if exist "%G3_LOCAL%" (
    start "" "%G3_LOCAL%"
    exit /b 0
)
echo [!] Khong tim thay "Goggle 3 LiveView.exe" trong thu muc G3_LiveView\.
pause
exit /b 1
