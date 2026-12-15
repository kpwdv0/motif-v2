@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
echo on > study.on
start "" /b C:\Users\kira\anaconda3\envs\motif\pythonw.exe studyawake.py
call runlog2.bat b_30s_bass2.txt livestuff.py checkpoint_grpo30s.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 bass2
call runlog2.bat b_30s_bass4.txt livestuff.py checkpoint_grpo30s.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 bass4
call runlog2.bat b_30m.txt livestuff.py checkpoint_grpo30m.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4
call runlog2.bat b_30m_bass2.txt livestuff.py checkpoint_grpo30m.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 bass2
C:\Users\kira\anaconda3\envs\motif\python.exe bassscore.py > b_scores.txt 2>&1
del /q study.on 2>nul
echo done > bass.done
