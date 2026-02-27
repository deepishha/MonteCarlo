

import numpy as np

def rn_generator(start,end):
    return np.random.uniform(start,end,(end-start))

x1 = rn_generator(-5,5)
x2 = rn_generator(-5,5)
x3 = rn_generator(-5,5)
y1 = rn_generator(-5,5)
y2 = rn_generator(-5,5)
y3 = rn_generator(-5,5)

x_sq = x1*x1 + x2*x2 + x3*x3
y_sq = y1*y1 + y2*y2 + y3*y3

diff = (x1-y1)**2 + (x2-y2)**2 + (x3-y3)**2
 
print(diff)

