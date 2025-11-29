import matplotlib.pyplot as plt
import pandas as pd
from backtester import SimpleBacktester, sma_cross_signals, bollinger_reversion, tsmom_signals, vol_target_signals

initial_capital=1000

#test strategies
def always_long(d):
    return pd.Series(1, index=d.index)

def always_flat(d):
    return pd.Series(0, index=d.index)

#load raw CSV
data = pd.read_csv("SPY.csv")

#at this point the first column is called 'Price' and the first two rows
#are 'Ticker' and 'Date'. we drop those two non-data rows.
data = data[~data["Price"].isin(["Ticker", "Date"])]

#convert the 'Price' column (which now contains strings like '1993-01-29')
#to actual datetime and use it as the index. we rename it to 'Date'
data["Price"] = pd.to_datetime(data["Price"])
data.set_index("Price", inplace=True)
data.index.name = "Date"

#force price columns to numeric (safety)
for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
    if col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

print(data.head())
print(type(data.index))
print(data.index[:5])


#run backtester
bt = SimpleBacktester(data, initial_capital, fee_per_trade=1.0)


print("-----------------------------------------------------")
res_long = bt.run(always_long)
print("ALWAYS LONG STATS:", res_long.stats)
final_equity_long = initial_capital * (1 + res_long.stats["total_return"])


print("-----------------------------------------------------")
res_flat = bt.run(always_flat)
print("ALWAYS FLAT STATS:", res_flat.stats)


print("-----------------------------------------------------")
res_sma = bt.run(lambda d: sma_cross_signals(d, fast=20, slow=50))
print("SMA 20/50 STATS:", res_sma.stats)
final_equity_sma = initial_capital * (1 + res_sma.stats["total_return"])


print("-----------------------------------------------------")
res_boll = bt.run(lambda d: bollinger_reversion(d, lookback=20, k=1))
print("Bollinger MR STATS:", res_boll.stats)


print("-----------------------------------------------------")
res_mom = bt.run(lambda d: tsmom_signals(d, lookback=126))
print("TS MOM (126d) STATS:", res_mom.stats)


print("-----------------------------------------------------")
res_vol = bt.run(lambda d: vol_target_signals(d, lookback=20, target_vol=0.10))
print("Vol-targeted SPY (10% vol) STATS:", res_vol.stats)
print("Final equity (vol-targeted SPY):", res_vol.equity_curve.iloc[-1])


print("-----------------------------------------------------")
print("Final equity (always long):", res_long.equity_curve.iloc[-1])
print("Final equity (SMA 20/50):", res_sma.equity_curve.iloc[-1])
print("Final equity (always flat):", res_flat.equity_curve.iloc[-1])
print("Final equity (ZTMR):", res_boll.equity_curve.iloc[-1])
print("Final equity (TSMOM):", res_mom.equity_curve.iloc[-1])

print("-----------------------------------------------------")
print("First 5 trades:")
print(res_sma.trades.head())


print("-----------------------------------------------------")
print("Number of trades:", res_sma.stats["num_trades"])
print("Win rate:", res_sma.stats["win_rate"])
print("Profit factor:", res_sma.stats["profit_factor"])
print("Average holding days:", res_sma.stats["avg_holding_days"])


#plot curves
res_long.equity_curve.plot(label="Always long")
res_sma.equity_curve.plot(label="SMA 20/50")
res_boll.equity_curve.plot(label="Z-score MR (20d, 1σ)")
res_mom.equity_curve.plot(label="TS Momentum (126d)")
res_vol.equity_curve.plot(label="Vol-targeted SPY (10% vol)")
plt.title("Equity curves")

plt.legend()
plt.show()

#to see leverage behaviour, recompute or log the leverage series
lev_series = vol_target_signals(data, lookback=20, target_vol=0.10)
print("Leverage stats:")
print(lev_series.describe())
