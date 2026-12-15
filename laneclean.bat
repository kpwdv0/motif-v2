@echo off
cd /d C:\Users\kira\motif-v2
:wait
if exist short.done goto go
timeout /t 30 /nobreak >nul
goto wait
:go
call runlog2.bat c_train.txt trainingtokens.py train exact_clean fresh full long exact weight3
call runlog2.bat c_listen.txt listeningtokens.py checkpoint_exact_clean.pt 20 3 full long exact chunk180 space fade fitkey
call runlog2.bat c_old.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey
echo done > clean.done
