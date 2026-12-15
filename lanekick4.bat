@echo off
cd /d C:\Users\kira\motif-v2
:wait
if not exist kick2.done (timeout /t 300 /nobreak >nul & goto wait)
call runlog2.bat k_g2.txt listeningtokens.py checkpoint_exact_long.pt 20 2 full long exact chunk180 space fade fitkey retry morph kick tunes
echo done > kick4.done
