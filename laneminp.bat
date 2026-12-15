@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
call runlog2.bat m_minp.txt livestuff.py checkpoint_grpo2.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 minp
call runlog2.bat m_t8minp.txt livestuff.py checkpoint_grpo2.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 minp temp0.8
echo done > minp.done
