@echo off
cd /d "%~dp0"
python -B "%~dp0lut_ui\app.py"
if errorlevel 1 pause
