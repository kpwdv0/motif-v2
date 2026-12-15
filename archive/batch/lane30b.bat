@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
del /q t30b.done 2>nul
call runlog2.bat t30_live.txt livestuff.py checkpoint_mixed30.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 ctx30
echo done > t30b.done
