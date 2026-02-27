import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from congruentialmethod import generate_random_numbers_cong as cong_random

random_num = cong_random(1000,756483)
ts = pd.Series(random_num)
def autocorr_plot(random_num):
    # Create a sample time series (e.g., a non-random series with a trend)
    ax = plt.gca()
    n = len(ts)
    data = ts.values
    mean =np.mean(data)
    variance = np.var(data)
    lags=np.arange(n)
    autocorr=[]

    for lag in lags:
        y1 = data[lag:]
        y2 = data[:-lag]
        corr = np.sum(y1-mean * y2.mean/variance)
        autocorr.append(corr)

    ax.plot(lags,autocorr)
    ax.set_title('Custom Autocorrelation Plot')
    ax.set_xlabel('Lag')
    ax.set_ylabel('Autocorrelation')

    return ax

np.random.seed(421232)
plt.figure(figsize=(10,5))
autocorr_plot(ts)
plt.show()


# # Generate and display the autocorrelation plot
# plt.figure(figsize=(10, 6)) # Optional: adjust figure size
# ax = pd.plotting.autocorrelation_plot(ts)
#
# # Optional: Add a title and customize further using the returned Axes object
# ax.set_title("Autocorrelation Plot for Sample Data")
# ax.set_xlabel("Lag")
# ax.set_ylabel("Autocorrelation")
#
# plt.show()

