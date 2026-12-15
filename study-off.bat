@echo off
cd /d C:\Users\kira\motif-v2
tailscale funnel reset
del /q study.on 2>nul
powershell -c "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'server.py' -and $_.Name -eq 'python.exe' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
