@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
:wait
if not exist minp.done (timeout /t 60 /nobreak >nul & goto wait)
call runlog2.bat c_ctx30.txt livestuff.py checkpoint_grpo2.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 ctx30
call runlog2.bat c_ctx20.txt livestuff.py checkpoint_grpo2.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 ctx20
echo done > ctx_dec.done
