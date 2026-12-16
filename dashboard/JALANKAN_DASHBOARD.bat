@echo off
cd /d "%~dp0"
echo Menjalankan Dashboard EAS SPS (Python + Rust + Gnuplot)...
where python >nul 2>nul
if %errorlevel%==0 (
    python server.py
) else (
    py server.py
)
pause
