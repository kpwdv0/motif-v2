@echo off
cd /d C:\Users\kira\motif-v2
set PYTHONUTF8=1
call runlog2.bat d_smoke_pairs.txt dpostuff.py pairs 50 checkpoint_mixedlen.pt
call runlog2.bat d_smoke_train.txt dpostuff.py train checkpoint_mixedlen.pt
