@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat l_cues.txt livestuff.py checkpoint_cues.pt 12 0.9
call runlog2.bat l_old.txt livestuff.py checkpoint_exact_long.pt 12 0.9
echo done > live.done
