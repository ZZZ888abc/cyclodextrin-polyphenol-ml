@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-web\Scripts\python.exe" (
  echo The local environment is missing. Run install_web.bat first.
  echo See webapp\usage_zh.txt for instructions.
  pause
  exit /b 1
)
".venv-web\Scripts\python.exe" run_web.py --check
if errorlevel 1 (
  echo Dependency or model check failed. See the error above.
  pause
  exit /b 1
)
echo Starting the local interface at http://127.0.0.1:8767
echo Keep this window open while using the interface. Press Ctrl+C here to stop.
".venv-web\Scripts\python.exe" run_web.py --port 8767 %*
if errorlevel 1 (
  echo The interface did not start or stopped with an error.
  pause
  exit /b 1
)
exit /b 0
