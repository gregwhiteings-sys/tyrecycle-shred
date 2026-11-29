@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-ai.txt pyinstaller
if errorlevel 1 goto failed
.venv\Scripts\python.exe model_bundle.py
if errorlevel 1 goto failed
.venv\Scripts\python.exe tests.py
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onedir --windowed --add-data "models;models" --add-data "testdata;testdata" --name TyreShredLab --collect-all rapidocr_onnxruntime --collect-all ultralytics --collect-binaries onnxruntime --exclude-module onnxruntime.quantization --exclude-module PySide6 --exclude-module PyQt6 --collect-all cv2 app.py
if errorlevel 1 goto failed
echo Built dist\TyreShredLab\TyreShredLab.exe. Keep the entire folder together.
pause
exit /b 0
:failed
echo Build failed. Read the error above.
pause
exit /b 1
