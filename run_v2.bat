@echo off
title Perovskite EL-IV Predictor v2.0
color 0A

echo.
echo  ============================================================
echo  #                                                          #
echo  #   ☀ PEROVSKITE EL-IV PREDICTOR v2.0                     #
echo  #   Physics-Informed ML with Full Equation Transparency    #
echo  #                                                          #
echo  #   Author: Jeykishan Kumar K                              #
echo  #   CPRI Bengaluru ^& IISc                                  #
echo  #                                                          #
echo  ============================================================
echo.

echo [1/3] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo  ERROR: Python not found! Install from python.org
    pause
    exit /b 1
)
echo  Python found!

echo.
echo [2/3] Installing dependencies...
python -m pip install streamlit numpy pandas matplotlib scipy --quiet
echo  Dependencies ready!

echo.
echo [3/3] Starting application...
echo.
echo  ============================================================
echo  #   Browser will open at: http://localhost:8501            #
echo  #   Press Ctrl+C to stop                                   #
echo  ============================================================
echo.

python -m streamlit run PerovskitePredictor_v2.py --server.port 8501

pause
