@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat l_b2.txt livestuff.py checkpoint_exact_long.pt 8 2 space full long exact fitkey retry kick tunes steady4 dry1 pitch batch
call runlog2.bat l_b3.txt livestuff.py checkpoint_exact_long.pt 8 3 full long exact fitkey retry kick tunes steady4 dry1 pitch batch
call runlog2.bat l_b4.txt livestuff.py checkpoint_exact_long.pt 8 4 full long exact fitkey retry kick tunes steady4 dry1 pitch batch
call runlog2.bat l_b6.txt livestuff.py checkpoint_exact_long.pt 8 6 full long exact fitkey retry kick tunes steady4 dry1 pitch batch
echo done > live4.done
