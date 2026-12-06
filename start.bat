@echo off
rem Billing me softly: dvoklik pokrece aplikaciju i otvara preglednik (vidi start.py).
setlocal
cd /d "%~dp0"
rem "py" je Pythonov pokretac za Windows; "python" iz WindowsApps je samo precac na Microsoft Store.
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 start.py %*
) else (
  python --version >nul 2>nul
  if errorlevel 1 (
    echo Python 3.10+ nije pronaden. Instaliraj ga s https://www.python.org/downloads/
    pause
    exit /b 1
  )
  python start.py %*
)
if errorlevel 1 pause
