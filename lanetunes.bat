@echo off
cd /d C:\Users\kira\motif-v2
:wait
if not exist retry2.done (timeout /t 300 /nobreak >nul & goto wait)
call runlog2.bat t_train.txt trainingtokens.py train tunes fresh full long exact weight3 tunes
call runlog2.bat t_old.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey tunes
call runlog2.bat t_new.txt listeningtokens.py checkpoint_tunes.pt 20 3 full long exact chunk180 space fade fitkey tunes
call runlog2.bat t_newrm.txt listeningtokens.py checkpoint_tunes.pt 20 3 full long exact chunk180 space fade fitkey tunes retry morph
call runlog2.bat t_oldrm.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey tunes retry morph
echo done > tunes.done
