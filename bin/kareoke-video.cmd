@echo off
set "PROJECT_DIRECTORY=%~dp0.."
"%PROJECT_DIRECTORY%\.venv\Scripts\python.exe" "%PROJECT_DIRECTORY%\scripts\kareoke_video.py" %*
