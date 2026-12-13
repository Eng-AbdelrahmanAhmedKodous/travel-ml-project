@echo off
cd /d "%~dp0"
echo ==== Building Docker image (first time needs internet, 2-5 min) ====
docker build -t travel-ml-api:1.0 .
if errorlevel 1 (echo. & echo BUILD FAILED - make sure Docker Desktop is open and shows Engine running & pause & exit /b 1)
docker rm -f travel-ml-api >nul 2>&1
docker run -d -p 8000:8000 --name travel-ml-api travel-ml-api:1.0
echo Waiting for API to start...
timeout /t 8 >nul
start http://localhost:8000/docs
echo. & echo DONE: API running at http://localhost:8000/docs
pause
