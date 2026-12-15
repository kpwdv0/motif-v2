@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat k_clean.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey retry morph kick
echo done > kick2.done
