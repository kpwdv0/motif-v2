@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat k_tunes.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey retry morph kick tunes
echo done > kick1.done
