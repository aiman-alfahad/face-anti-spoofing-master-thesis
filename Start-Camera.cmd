@echo off
setlocal
cd /d "%~dp0"
set "APPENV=%LOCALAPPDATA%\FaceAntiSpoofing\py311"
if not exist "%APPENV%\Scripts\python.exe" (
  py -3.11 -m venv "%APPENV%" || goto error
)
"%APPENV%\Scripts\python.exe" -m pip install -r camera\requirements.txt || goto error
"%APPENV%\Scripts\python.exe" camera\live.py || goto error
exit /b
:error
echo Install Python 3.11 x64 with the Python launcher and check your camera and internet connection.
pause
exit /b 1
