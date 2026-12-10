@echo off
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv || python -m venv .venv
)
call .venv\Scripts\activate.bat
python -c "import torch" 2>nul || pip install -r requirements.txt
python dataforge.py
