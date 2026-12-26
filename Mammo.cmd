@echo off
setlocal
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
"%LOCALAPPDATA%\Python\pythoncore-3.15-64\pythonw.exe" "%~dp0mammo.py"
