#!/bin/bash
# turns the study on at bart's public link. bash deploy/bart-on.sh [checkpoint]
B="-o HostName=$BART_HOST"
ssh $B bart "powershell -c \"(Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='cmd /c C:\Users\kira\motif-v2\study-on.bat $1'}).ReturnValue\"" >/dev/null
echo "loading the model..."
for i in $(seq 60); do
    ssh $B bart "curl -s -o nul -w %{http_code} http://127.0.0.1:8765/" 2>/dev/null | grep -q 200 && break
    sleep 5
done
ssh $B bart "tailscale funnel --bg 8765"
