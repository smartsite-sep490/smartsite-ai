@echo off
setlocal
chcp 65001 >nul
title SmartSite - Dung camera va AI
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" -I -m smartsite_ai.tools.manual_session stop "%~dp0."
if errorlevel 1 (
 echo Chưa xác nhận dừng. Hãy đóng cửa sổ SmartSite đang chạy.
 pause
 exit /b 1
)
echo SmartSite đã dừng. Phiên tiếp theo chỉ chạy khi bạn mở lại.
exit /b 0
