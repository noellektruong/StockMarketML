import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

SIGNAL_FILE = Path("regression_signal_history.csv")
TRADE_LOG = Path("regression_trade_log.csv")
ORDER_DOLLARS = 5000       # size of each BUY
MAX_BAR_AGE_HOURS = 24     # skip trading if the newest signal is older than this

key = os.environ.get("APCA_REG_KEY_ID")
secret = os.environ.get("APCA_REG_SECRET_KEY")
dry_run = os.environ.get("ALPACA_DRY_RUN", "0") == "1"

if not key or not secret:
    print("ERROR: APCA_REG_KEY_ID / APCA_REG_SECRET_KEY are not set.")
    sys.exit(1)

client = TradingClient(key, secret, paper=True)


def log_trade(symbol, side, dollars, status):
    row = pd.DataFrame([{
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "side": side,
        "dollars": dollars,
        "status": status,
    }])
    if TRADE_LOG.exists():
        row = pd.concat([pd.read_csv(TRADE_LOG), row], ignore_index=True)
    row.to_csv(TRADE_LOG, index=False)


def main():
    account = client.get_account()
    print(f"Regression account status={account.status} equity=${float(account.equity):,.2f} "
          f"cash=${float(account.cash):,.2f} dry_run={dry_run}")

    if not SIGNAL_FILE.exists():
        print("No regression_signal_history.csv yet. Nothing to trade.")
        return

    sig = pd.read_csv(SIGNAL_FILE)
    sig["ts_utc"] = pd.to_datetime(sig["ts_utc"], utc=True)
    latest = sig.sort_values("ts_utc").groupby("symbol").tail(1)

    market_open = client.get_clock().is_open
    positions = {p.symbol: float(p.market_value) for p in client.get_all_positions()}

    for _, row in latest.iterrows():
        symbol = row["symbol"]
        signal = str(row["signal"]).upper()
        age_h = (datetime.now(timezone.utc) - row["ts_utc"]).total_seconds() / 3600
        held = positions.get(symbol, 0.0)
        print(f"{symbol}: signal={signal.lower()} held=${held:,.2f} bar_age={age_h:.1f}h")

        if age_h > MAX_BAR_AGE_HOURS:
            print("  No trade: signal data is stale")
            continue
        if not market_open:
            print("  No trade: market is closed")
            continue

        if signal == "BUY" and held <= 0:
            print(f"  BUY ${ORDER_DOLLARS}" + (" (dry run, not sent)" if dry_run else ""))
            if not dry_run:
                client.submit_order(MarketOrderRequest(
                    symbol=symbol, notional=ORDER_DOLLARS,
                    side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
            log_trade(symbol, "BUY", ORDER_DOLLARS, "dry_run" if dry_run else "submitted")
        elif signal == "SELL" and held > 0:
            print(f"  SELL (close position ${held:,.2f})" + (" (dry run, not sent)" if dry_run else ""))
            if not dry_run:
                client.close_position(symbol)
            log_trade(symbol, "SELL", round(held, 2), "dry_run" if dry_run else "submitted")
        else:
            print("  No trade: hold signal, or nothing to buy/sell")


if __name__ == "__main__":
    main()
