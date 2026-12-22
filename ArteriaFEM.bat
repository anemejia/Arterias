@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -m arteriafem.gui
) else (
  python -m arteriafem.gui
)
