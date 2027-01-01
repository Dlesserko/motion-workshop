@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
py -3.11 -B -u train.py
pause
