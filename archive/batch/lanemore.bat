@echo off
cd /d C:\Users\kira\motif-v2
call C:\Users\kira\motif-v2\runlog.bat m_g4.txt listeningtokens.py checkpoint_exact_long.pt 20 4 full long exact chunk180
call C:\Users\kira\motif-v2\runlog.bat m_pitch.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact pitch chunk180
call C:\Users\kira\motif-v2\runlog.bat m_train.txt trainingtokens.py train exact_w6 fresh full long exact weight6
call C:\Users\kira\motif-v2\runlog.bat m_listen.txt listeningtokens.py checkpoint_exact_w6.pt 20 3 full long exact chunk180
echo LANEDONE > more.done
