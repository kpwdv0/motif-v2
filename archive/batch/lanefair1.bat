@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat f_base.txt listeningtokens.py checkpoint_exact_long.pt 40 3 full long exact chunk180 space fade fitkey tunes fair test
echo done > fair1.done
