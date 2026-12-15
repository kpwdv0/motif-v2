@echo off
cd /d C:\Users\kira\motif-v2
:wait
tasklist /fi "PID eq 2144" | find "python.exe" >nul
if errorlevel 1 goto go
ping -n 61 127.0.0.1 >nul
goto wait
:go
call C:\Users\kira\motif-v2\runlog2.bat k_listen.txt listeningtokens.py checkpoint_exact_keys.pt 20 3 full long exact chunk180 space fade keys
call C:\Users\kira\motif-v2\runlog2.bat m_fade.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade
echo LANEDONE > fix.done
