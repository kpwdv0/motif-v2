@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat fk_keys.txt listeningtokens.py checkpoint_exact_keys.pt 20 3 full long exact chunk180 space fade keys fitkey
call runlog2.bat fk_cur.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey
echo done > fitkey.done
