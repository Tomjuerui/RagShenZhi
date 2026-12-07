@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Docker Desktop...
tasklist /FI "IMAGENAME eq Docker Desktop.exe" | findstr /I /C:"Docker Desktop.exe" >nul
if errorlevel 1 start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"

set /a n=0
:wait_engine
docker info >nul 2>&1
if not errorlevel 1 goto engine_ok
set /a n+=1
if %n% GEQ 60 goto engine_fail
ping -n 3 127.0.0.1 >nul
goto wait_engine
:engine_fail
echo Docker engine not ready after 120s. Start Docker Desktop manually, then rerun start.bat.
pause
exit /b 1
:engine_ok

echo [2/4] postgres + neo4j...
docker compose up -d

set /a n=0
:wait_db
set "PG="
set "NEO="
for /f %%h in ('docker inspect -f "{{.State.Health.Status}}" shenzhi-postgres 2^>nul') do set PG=%%h
for /f %%h in ('docker inspect -f "{{.State.Health.Status}}" shenzhi-neo4j 2^>nul') do set NEO=%%h
if /I "%PG%"=="healthy" if /I "%NEO%"=="healthy" goto db_ok
set /a n+=1
if %n% GEQ 45 goto db_fail
ping -n 3 127.0.0.1 >nul
goto wait_db
:db_fail
echo Databases not healthy after 90s. Check: docker compose ps
pause
exit /b 1
:db_ok

echo [3/4] backend :8001...
start "ShenZhi Backend :8001" cmd /k ".venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001"

echo [4/4] frontend :5173...
cd /d "%~dp0web"
set "VITE_API_PROXY=http://127.0.0.1:8001"
start "ShenZhi Frontend :5173" cmd /k "pnpm dev --port 5173"

echo.
echo Frontend: http://127.0.0.1:5173/knowledge
echo Backend:  http://127.0.0.1:8001/health
echo pgAdmin:  http://127.0.0.1:5050
