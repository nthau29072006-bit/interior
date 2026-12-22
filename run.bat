@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Khong tim thay Python. Hay cai Python 3.10+ va them vao PATH.
    pause
    exit /b 1
)

.\.venv\Scripts\python.exe -m streamlit run pipeline_test/app.py
if errorlevel 1 (
    echo.
    echo Khoi dong that bai. Hay cai cac thu vien phu thuoc truoc.
    echo Chay: python -m pip install -r requirements.txt
    pause
    exit /b 1
)

endlocal
