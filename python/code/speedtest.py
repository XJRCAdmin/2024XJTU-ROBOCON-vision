from main import *
import time
state = "1+0+0+2+0+0+0+0+0+1+0+0+2+0+0+0+0+0+0+0+1+1.2+1.33+1.666" #15栈内球 5框上方空间 4速度比
init()
t1 = time.time()
action = run(state)
t2 = time.time()
print(f"{t2-t1}")
print(action)