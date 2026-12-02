@echo off
cd /d "%~dp0"
echo Launching FlyLab Quadrotor Drone RL Simulation...
uv run python scripts/quad_drone_rl.py
if errorlevel 1 (
    echo.
    echo Simulation exited with an error.
    pause
)
