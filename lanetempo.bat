@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat tempotest.txt tempotest.py checkpoint_exact_long.pt 20 3 full long exact chunk180
echo done > tempo.done
