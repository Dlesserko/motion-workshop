@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
py -3.11 -B -u workshop.py
if errorlevel 1 pause
