@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat b_check.txt boostcheck.py
call runlog2.bat l_boost2.txt livestuff.py checkpoint_mixedlen.pt 8 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 boost2
call runlog2.bat l_boost4.txt livestuff.py checkpoint_mixedlen.pt 8 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 boost4
echo done > boost.done
