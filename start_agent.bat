@echo off
title R2 IA
cd /d C:\Proyectos\local-ai-gtx1650-lab
call .venv\Scripts\activate.bat
python src\exp03_web_search_agent.py
pause
