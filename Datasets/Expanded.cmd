@echo off
setlocal
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
"%USERPROFILE%\AppData\Local\Python\pythoncore-3.15-64\python.exe" -B -u Sources\cbis_monitor.py "%~1"

