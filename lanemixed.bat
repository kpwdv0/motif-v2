@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat t_mixed.txt trainingtokens.py train mixedlen fresh full long exact weight3 transpose secs3
call runlog2.bat l_mixed.txt livestuff.py checkpoint_mixedlen.pt 8 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3
call runlog2.bat l_oldsecs.txt livestuff.py checkpoint_exact_long.pt 8 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3
echo done > mixed.done
