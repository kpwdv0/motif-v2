@echo off
cd /d C:\Users\kira\motif-v2
:wait
if not exist C:\Users\kira\data\token-cache-test.pkl (timeout /t 30 /nobreak >nul & goto wait)
call runlog2.bat f_rm.txt listeningtokens.py checkpoint_exact_long.pt 40 3 full long exact chunk180 space fade fitkey tunes fair test retry morph lean
echo done > fair2.done
