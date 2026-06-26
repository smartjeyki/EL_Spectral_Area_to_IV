@echo off
echo ============================================================
echo    PEROVSKITE EL-IV PREDICTOR - Web Application
echo    Physics-Informed ML for Solar Cell Characterization
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation
    pause
    exit /b 1
)

echo Python found. Checking/Installing dependencies...
echo.

REM Install requirements
pip install streamlit numpy pandas matplotlib scipy scikit-learn --quiet

echo.
echo Dependencies installed successfully!
echo.
echo ============================================================
echo    Starting web application...
echo    The app will open in your default web browser
echo    If it doesn't, go to: http://localhost:8501
echo ============================================================
echo.
echo Press Ctrl+C to stop the server
echo.

REM Run Streamlit using python -m (this always works)
python -m streamlit run PerovskitePredictor.py --server.port 8501

pause
