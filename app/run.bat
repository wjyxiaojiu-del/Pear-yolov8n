@echo off
echo Starting Pear Detector...
echo Open http://localhost:7860 in your browser
cd /d "%~dp0.."
python -X utf8 app\app.py
pause
