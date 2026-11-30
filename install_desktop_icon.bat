@echo off
rem Doppelklick: legt Desktop-Icon und Startmenue-Eintrag fuer die FEM-GUI an.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_desktop_icon.ps1" %*
echo.
pause
