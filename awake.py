import ctypes
import os
import time

# keeps windows from sleeping while the night queue runs, goes back to normal once night.done shows up
ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
while not os.path.exists("night.done"):
    time.sleep(60)
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
