@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist venv (
    py -3.12 -m venv venv
)
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist model\model.bin (
    python download_model.py
)
echo.
echo Setup complete. Double-click run.bat to start Rich-STT.
pause
