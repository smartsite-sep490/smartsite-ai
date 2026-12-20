@echo off
setlocal
chcp 65001 >nul
title SmartSite - Camera va AI
cd /d "%~dp0"
echo SmartSite - Camera, AI và tunnel
echo Giữ cửa sổ này mở khi sử dụng. Có thể đóng tab trình duyệt.
echo Để dừng, mở Stop-SmartSite.cmd hoặc đóng cửa sổ này.
echo.
"%~dp0venv\Scripts\python.exe" -I -m smartsite_ai.tools.manual_session start "%~dp0."
set "rc=%ERRORLEVEL%"
if "%rc%"=="0" exit /b 0
if "%rc%"=="2" (echo SmartSite đã mở hoặc thư mục phiên đang bận.) else (echo SmartSite đã dừng. Kiểm tra cấu hình, bộ nhớ và cổng camera trước khi mở lại.)
pause
exit /b %rc%
