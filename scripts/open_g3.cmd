@echo off
setlocal
set "ROOT=%~dp0.."
set "G3_LOCAL=%ROOT%\G3_LiveView\Goggle 3 LiveView.exe"
set "G3_HANDOFF=%ROOT%\Drone_Dashboard_Ban_Giao\Drone_Dashboard\G3_LiveView\Goggle 3 LiveView.exe"

if exist "%G3_LOCAL%" (
    start "" "%G3_LOCAL%"
    exit /b 0
)
if exist "%G3_HANDOFF%" (
    start "" "%G3_HANDOFF%"
    exit /b 0
)
echo [!] Khong tim thay "Goggle 3 LiveView.exe" trong G3_LiveView\ hoac Drone_Dashboard_Ban_Giao\.
pause
exit /b 1
