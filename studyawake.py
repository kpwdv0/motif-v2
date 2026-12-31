import ctypes
import os
import time

ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
while os.path.exists("study.on"):
    time.sleep(30)
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
