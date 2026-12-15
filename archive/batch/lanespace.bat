@echo off
cd /d C:\Users\kira\motif-v2
:wait
if exist ctx.done goto go
ping -n 61 127.0.0.1 >nul
goto wait
:go
call C:\Users\kira\motif-v2\runlog.bat m_space.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade
echo LANEDONE > space.done
