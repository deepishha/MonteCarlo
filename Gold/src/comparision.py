import ruptures as rpt

def run_pelt_comparison(data_array):
    # PELT: Frequentist optimization baseline
    algo = rpt.Pelt(model="l2").fit(data_array)
    result = algo.predict(pen=10) # Penalty for number of breaks
    return result

def run_binary_seg(data_array):
    algo = rpt.Binseg(model="l2").fit(data_array)
    result = algo.predict(n_bkps=1)
    return result