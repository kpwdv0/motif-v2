#!/bin/bash
# turns the public link and the server off
B="-o HostName=$BART_HOST"
ssh $B bart "C:\Users\kira\motif-v2\study-off.bat"
echo off
