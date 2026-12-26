@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist venv\Scripts\activate.bat (
    echo Please run setup.bat first.
    pause
    exit /b 1
)
call venv\Scripts\activate
pip install pyinstaller
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

set EXTRA=
pip show hf_xet >nul 2>&1 && set EXTRA=--collect-all hf_xet
set LITE=0
if /I "%1"=="lite" set LITE=1

pyinstaller --noconfirm --clean --windowed --name Rich-STT --icon assets\icon.ico ^
  --add-data "assets;assets" %EXTRA% ^
  --collect-all faster_whisper --collect-all ctranslate2 --collect-all onnxruntime ^
  --collect-all av --collect-all tokenizers --collect-all _sounddevice_data ^
  --collect-all docx --hidden-import huggingface_hub ^
  app.py
if errorlevel 1 (
    echo Build failed.
    pause
    exit /b 1
)

rem Copy the NVIDIA runtime DLLs next to the exe (GPU support)
set NV=venv\Lib\site-packages\nvidia
if "%LITE%"=="0" (
    for %%d in (cublas cudnn) do (
        if exist "%NV%\%%d\bin" xcopy /E /I /Y /Q "%NV%\%%d\bin" "dist\Rich-STT\nvidia\%%d\bin" >nul
    )
)
copy /Y README.md dist\Rich-STT\ >nul
copy /Y LICENSE dist\Rich-STT\ >nul
copy /Y THIRD_PARTY_NOTICES.md dist\Rich-STT\ >nul

rem Zip it for GitHub Releases (build.bat lite = small CPU-only build)
if not exist release mkdir release
set ZIPNAME=Rich-STT-v1.0.0-win64.zip
if "%LITE%"=="1" set ZIPNAME=Rich-STT-v1.0.0-win64-lite.zip
if exist release\%ZIPNAME% del release\%ZIPNAME%
tar -a -c -f release\%ZIPNAME% -C dist Rich-STT

echo.
echo Done.
echo   Test:    dist\Rich-STT\Rich-STT.exe
echo   Release: release\%ZIPNAME%
pause
