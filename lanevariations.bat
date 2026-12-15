@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat v_train.txt trainingtokens.py train variations fresh full long exact weight3 variations
call runlog2.bat v_listen.txt listeningtokens.py checkpoint_variations.pt 20 3 full long exact chunk180 space fade fitkey
call runlog2.bat h_aria.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey aria
call runlog2.bat h_away.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey away
call runlog2.bat h_train.txt trainingtokens.py train handover fresh full long exact weight3 handover
call runlog2.bat h_listen.txt listeningtokens.py checkpoint_handover.pt 20 3 full long exact chunk180 space fitkey handover
echo done > variations.done
