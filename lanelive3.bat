@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat l_all.txt livestuff.py checkpoint_exact_long.pt 12 2 full long exact space fitkey retry kick tunes fair steady4 dry1 pitch
call runlog2.bat l_nopitch.txt livestuff.py checkpoint_exact_long.pt 12 2 full long exact space fitkey retry kick tunes fair steady4 dry1
call runlog2.bat l_ahead4.txt livestuff.py checkpoint_exact_long.pt 12 2 full long exact space fitkey retry kick tunes fair steady4 dry1 pitch ahead4
echo done > live3.done
