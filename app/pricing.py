import numpy as np
import pandas as pd

def demand(price, ref_price, ref_bookings, elasticity):
    change = (price - ref_price) / ref_price
    return np.maximum(ref_bookings * (1 + elasticity * change), 0)

def optimise(ref_price, ref_bookings, elasticity, seats, low, high):
    prices = np.linspace(low, high, 401)
    sold = np.minimum(demand(prices, ref_price, ref_bookings, elasticity), seats)
    revenue = prices * sold
    best = revenue.argmax()
    return prices[best], sold[best], revenue[best]

def features(days, ratio, weekend=0, holiday=0):
    days = np.asarray(days)
    X = pd.DataFrame({f"d_{d}": (days == d).astype(float) for d in range(1, 50)})
    X["log_ratio"] = np.log(ratio)
    X["weekend"] = weekend
    X["holiday"] = holiday
    return X

def best_price(model, market, days, seats, weekend=0, holiday=0):
    ratios = np.linspace(0.8, 1.2, 81)
    remaining = np.arange(1, days + 1)
    sold = np.array([min(model.predict(features(remaining, r, weekend, holiday)).sum(), seats)
                     for r in ratios])
    revenue = market * ratios * sold
    i = revenue.argmax()
    return market * ratios[i], sold[i], revenue[i]