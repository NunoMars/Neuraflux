@echo off
setlocal
cd /d "%~dp0"
where py.exe >nul 2>nul
if errorlevel 1 goto fallback
py -3.15 -c "import sys; sys.exit(int(sys.version_info[:2].__lt__((3,15))))" >nul 2>nul
if errorlevel 1 goto fallback
py -3.15 "%~dp0scripts\bootstrap_gui.py" %*
goto result
:fallback
where python.exe >nul 2>nul
if errorlevel 1 goto missing
python -c "import sys; sys.exit(int(sys.version_info[:2].__lt__((3,15))))" >nul 2>nul
if errorlevel 1 goto missing
python "%~dp0scripts\bootstrap_gui.py" %*
goto result
:missing
echo Neuraflux requires Python 3.15 or newer. Install Python 3.15, then try again.
echo See README.md for setup or activate your Python 3.15 environment.
pause
exit /b 2
:result
if errorlevel 1 pause
