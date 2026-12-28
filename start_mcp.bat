@echo off
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" -m src.server.mcp_server
