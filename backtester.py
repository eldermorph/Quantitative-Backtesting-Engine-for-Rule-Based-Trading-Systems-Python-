
import pandas as pd
import numpy as np

class BacktestResult:
    def __init__(self, equity_curve, trades, stats):
        self.equity_curve = equity_curve  #series of portfolio value
        self.trades = trades              #dataframe of trade points
        self.stats = stats                #dict of summary metrics

class SimpleBacktester:
    def __init__(self, data, initial_capital=10000, fee_per_trade=1.0):
        """
        data: dataframe with at least a 'Close' column, indexed by datetime.
        """
        self.data = data.copy()
        self.initial_capital = initial_capital
        self.fee_per_trade = fee_per_trade

    def run(self, generate_signals):
        """
        generate_signals: function(data) -> series of positions
                          (1 = long, 0 = flat, -1 = short)
        """
        df = self.data.copy()

        #1) trading signals
        df["position"] = generate_signals(df).fillna(0)

        #assume we trade at next day's open, shift positions
        df["position_shifted"] = df["position"].shift(1).fillna(0)

        #2) asset returns
        df["asset_ret"] = df["Close"].pct_change().fillna(0)

        #3) strategy returns
        df["strategy_ret"] = df["position_shifted"] * df["asset_ret"]

        #4) transaction costs when position changes
        df["trade"] = df["position_shifted"].diff().fillna(0).abs()
        df["fee"] = df["trade"] * (self.fee_per_trade / self.initial_capital)

        df["net_ret"] = df["strategy_ret"] - df["fee"]

        #5) equity curve
        df["equity"] = self.initial_capital * (1 + df["net_ret"]).cumprod()

        #5b) build per-trade log (one row per completed trade)
        trades_list = []
        current_pos = 0
        entry_idx = None
        entry_equity = None

        for idx, row in df.iterrows():
            pos = row["position_shifted"]

            #open new position from flat
            if current_pos == 0 and pos != 0:
                current_pos = pos
                entry_idx = idx
                entry_equity = row["equity"]

            #close position to flat
            elif current_pos != 0 and pos == 0:
                exit_idx = idx
                exit_equity = row["equity"]
                trade_ret = exit_equity / entry_equity - 1
                diff = exit_idx - entry_idx
                holding_days = diff.days if hasattr(diff, "days") else diff


                trades_list.append(
                    {
                        "entry_date": entry_idx,
                        "exit_date": exit_idx,
                        "direction": current_pos,
                        "entry_equity": entry_equity,
                        "exit_equity": exit_equity,
                        "return": trade_ret,
                        "holding_days": holding_days,
                    }
                )

                current_pos = 0
                entry_idx = None
                entry_equity = None

            #reversal: long -> short or short -> long
            elif current_pos != 0 and pos != 0 and pos != current_pos:
                #close old
                exit_idx = idx
                exit_equity = row["equity"]
                trade_ret = exit_equity / entry_equity - 1
                diff = exit_idx - entry_idx
                holding_days = diff.days if hasattr(diff, "days") else diff


                trades_list.append(
                    {
                        "entry_date": entry_idx,
                        "exit_date": exit_idx,
                        "direction": current_pos,
                        "entry_equity": entry_equity,
                        "exit_equity": exit_equity,
                        "return": trade_ret,
                        "holding_days": holding_days,
                    }
                )

                #open new
                current_pos = pos
                entry_idx = idx
                entry_equity = row["equity"]

        trades_df = pd.DataFrame(trades_list)


        #6) portfolio-level statistics
        total_ret = df["equity"].iloc[-1] / self.initial_capital - 1
        ann_ret = (1 + total_ret) ** (252 / len(df)) - 1 if len(df) > 0 else 0
        ann_vol = df["net_ret"].std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol != 0 else np.nan

        #proper max drawdown: worst peak-to-trough decline
        peak = df["equity"].cummax()
        drawdown = df["equity"] / peak - 1.0      #<= 0
        max_dd = -drawdown.min()                  #positive fraction

        #7) trade statistics
        if trades_df.empty:
            num_trades = 0
            avg_trade_ret = np.nan
            win_rate = np.nan
            avg_win = np.nan
            avg_loss = np.nan
            profit_factor = np.nan
            avg_holding = np.nan
            max_consec_wins = 0
            max_consec_losses = 0
        else:
            num_trades = len(trades_df)
            avg_trade_ret = trades_df["return"].mean()
            wins = trades_df["return"] > 0
            losses = trades_df["return"] < 0

            win_rate = wins.mean()  #fraction of trades that are winners
            avg_win = trades_df.loc[wins, "return"].mean() if wins.any() else np.nan
            avg_loss = trades_df.loc[losses, "return"].mean() if losses.any() else np.nan

            win_sum = trades_df.loc[wins, "return"].sum()
            loss_sum = trades_df.loc[losses, "return"].sum()
            profit_factor = win_sum / abs(loss_sum) if loss_sum < 0 else np.nan

            avg_holding = trades_df["holding_days"].mean()

            #max consecutive wins / losses
            def max_streak(bool_series, value=True):
                run = max_run = 0
                for x in bool_series:
                    if x == value:
                        run += 1
                        if run > max_run:
                            max_run = run
                    else:
                        run = 0
                return max_run

            max_consec_wins = max_streak(wins, True)
            max_consec_losses = max_streak(losses, True)

        stats = {
            "total_return": total_ret,
            "annual_return": ann_ret,
            "annual_vol": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "num_trades": num_trades,
            "avg_trade_return": avg_trade_ret,
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "avg_holding_days": avg_holding,
            "max_consec_wins": max_consec_wins,
            "max_consec_losses": max_consec_losses,
        }

        return BacktestResult(df["equity"], trades_df, stats)


#8) strats
def sma_cross_signals(data, fast=20, slow=50):
    sma_fast = data["Close"].rolling(fast).mean()
    sma_slow = data["Close"].rolling(slow).mean()
    signal = (sma_fast > sma_slow).astype(int)
    return signal

#mean reversion, the z score signals (bollinger)
def bollinger_reversion(data, lookback=20, k=1):
    sma = data["Close"].rolling(lookback).mean()
    std = data["Close"].rolling(lookback).std()
    z = (data["Close"] - sma) / std
    signal = (z < -k).astype(int)   #go long when price is 2 std below mean
    return signal

#time series momentum 
def tsmom_signals(data, lookback=126):
    #L-day simple return: (P_t - P_{t-L}) / P_{t-L}
    mom = data["Close"].pct_change(lookback)
    #position = 1 if momentum > 0, else 0
    signal = (mom > 0).astype(int)
    return signal


def vol_target_signals(data, lookback=20, target_vol=0.10, annualisation=252, max_leverage=3.0):
    #daily simple returns
    ret = data["Close"].pct_change()
    #rolling realised daily volatility
    daily_vol = ret.rolling(lookback).std()
    #convert to annualised realised vol
    realised_annual_vol = daily_vol * np.sqrt(annualisation)
    #desired leverage = target_vol / realised_vol
    leverage = target_vol / realised_annual_vol
    #avoid division by zero and huge leverage
    leverage = leverage.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    leverage = leverage.clip(lower=0.0, upper=max_leverage)
    #we are always long, scaled by leverage
    return leverage
