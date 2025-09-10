from main import *
import time
state = "1+0+0+2+0+0+0+0+0+1+0+0+2+0+0+0+0+0+0+0+0.25+0.25+0.25+0.25"
t1 = time.time()
action = x1(state)
t2 = time.time()
print(f"{t2-t1}")
print(action)