@echo off
REM Platformu baslatir: tarayicida http://localhost:8501 acilir. Kapatmak icin bu pencereyi kapatin.
cd /d "%~dp0"
call venv\Scripts\activate.bat
python -m streamlit run src\web_app.py --browser.gatherUsageStats false
pause
