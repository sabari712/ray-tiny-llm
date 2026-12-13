@echo off
rem Start Ray (through Ollama) with the intro screen. Usage: .\ray   or   .\ray --no-intro
python "%~dp0ray_chat.py" %*
