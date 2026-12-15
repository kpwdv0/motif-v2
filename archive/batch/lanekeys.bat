@echo off
cd /d C:\Users\kira\motif-v2
:wait
if exist space.done goto go
ping -n 61 127.0.0.1 >nul
goto wait
:go
call C:\Users\kira\motif-v2\runlog.bat k_train.txt trainingtokens.py train exact_keys fresh full long exact weight3 transpose
call C:\Users\kira\motif-v2\runlog.bat k_listen.txt listeningtokens.py checkpoint_exact_keys.pt 20 3 full long exact chunk180 space fade keys
echo LANEDONE > keys.done
