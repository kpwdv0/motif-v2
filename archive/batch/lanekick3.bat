@echo off
cd /d C:\Users\kira\motif-v2
:wait
if not exist kick1.done (timeout /t 300 /nobreak >nul & goto wait)
call runlog2.bat k_vars.txt listeningtokens.py checkpoint_variations.pt 20 3 full long exact chunk180 space fade fitkey retry morph kick tunes
echo done > kick3.done
