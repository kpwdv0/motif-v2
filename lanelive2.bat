@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat l_cues3.txt livestuff.py checkpoint_cues.pt 12 0.9 3
call runlog2.bat l_old3.txt livestuff.py checkpoint_exact_long.pt 12 0.9 3
call runlog2.bat l_cues5.txt livestuff.py checkpoint_cues.pt 12 0.9 5
echo done > live2.done
