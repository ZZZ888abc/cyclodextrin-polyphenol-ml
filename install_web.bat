@echo off
setlocal
cd /d "%~dp0"
echo Installing the local SDF prediction interface.
echo Required: 64-bit Python 3.12 and an internet connection for first setup.
echo You may also run: install_web.bat "path\to\python.exe"
echo.
if exist ".venv-web\Scripts\python.exe" goto check_environment
if not "%~1"=="" goto custom_python
py -3.12 -c "import struct,sys; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 (
  py -3.12 -m venv ".venv-web"
  if errorlevel 1 goto failed
  goto check_environment
)
python -c "import struct,sys; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 (
  python -m venv ".venv-web"
  if errorlevel 1 goto failed
  goto check_environment
)
echo ERROR: 64-bit Python 3.12 was not found.
echo Install Python 3.12 from https://www.python.org/downloads/windows/
echo Then run this file again. See webapp\usage_zh.txt for details.
goto failed
:custom_python
"%~1" -c "import struct,sys; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8"
if errorlevel 1 goto failed
"%~1" -m venv ".venv-web"
if errorlevel 1 goto failed
:check_environment
".venv-web\Scripts\python.exe" -c "import struct,sys; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8, 'Use 64-bit Python 3.12 for this environment.'"
if errorlevel 1 goto failed
".venv-web\Scripts\python.exe" -m pip install -r requirements-web.txt
if errorlevel 1 goto failed
".venv-web\Scripts\python.exe" run_web.py --check
if errorlevel 1 goto failed
echo.
echo Setup complete. Double-click start_web.bat to open the interface.
pause
exit /b 0
:failed
echo.
echo Setup did not complete. Read the error above and webapp\usage_zh.txt.
pause
exit /b 1
