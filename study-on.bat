@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
set "CKPT=%~1"
if "%CKPT%"=="" set "CKPT=checkpoint_grpo30s.pt"
echo on > study.on
start "" /b C:\Users\kira\anaconda3\envs\motif\pythonw.exe studyawake.py
C:\Users\kira\anaconda3\envs\motif\python.exe server.py %CKPT% 8765 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 ctx30 > study_server.txt 2>&1
