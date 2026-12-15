#!/bin/bash
# copies what the server needs to the aws machine. run from ~/motif-v2 on the mac
# bash deploy/upload.sh <machine ip> <key.pem> <checkpoint on bart>
set -e
IP=$1
PEM=$2
CKPT=$3
B="-o HostName=$BART_HOST"

# bf16 copy so it's half the size to upload, the server runs in bf16 anyway
ssh $B bart "cd /d C:\Users\kira\motif-v2 & C:\Users\kira\anaconda3\envs\motif\python.exe -c \"import torch; torch.save({k: v.bfloat16() for k, v in torch.load('$CKPT').items()}, 'study_ckpt.pt')\""
mkdir -p ~/study-upload
scp $B bart:C:/Users/kira/motif-v2/study_ckpt.pt ~/study-upload/checkpoint.pt
scp $B bart:C:/Users/kira/data/token-cache-test.pkl ~/study-upload/

ssh -i $PEM ubuntu@$IP "mkdir -p motif/site data"
scp -i $PEM server.py listeningtokens.py tokenstuff.py strictstuff.py doingstuff.py ~/study-upload/checkpoint.pt ubuntu@$IP:motif/
scp -i $PEM site/index.html ubuntu@$IP:motif/site/
scp -i $PEM ~/study-upload/token-cache-test.pkl ubuntu@$IP:data/
scp -i $PEM deploy/setup.sh ubuntu@$IP:
