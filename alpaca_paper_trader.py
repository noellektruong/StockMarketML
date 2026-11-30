"""
Alpaca PAPER trading driven by daily_signal_history.csv.

- Hard-wired to the paper endpoint (paper=True). It cannot touch a live account.
- Long-only: BUY -> hold target % of equity, SELL -> close position, HOLD -> do nothing.
- Idempotent: client_order_id = date + symbol + side, so re-running the same day
  will not double-buy.
- Env vars:
    APCA_API_KEY_ID, APCA_API_SECRET_KEY   (required)
    ALPACA_DRY_RUN=1                       (log decisions, place no orders)
    FORCE_SIGNAL="HSY=buy"                 (testing only: override the model signal)
    TARGET_WEIGHT=0.10                     (fraction of equity per BUY symbol)
    MAX_ORDER_USD=5000                     (cap on a single order)
    MIN_TRADE_USD=5                        (ignore tiny rebalances)
"""
import os
import sys
import datetime as dt

import pandas as pd
from alpaca.common.exceptions import APIError
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

# ---- Config (adapt these to your signal file) --------------------------------
SIGNAL_FILE = "daily_signal_history.csv"
SYMBOL_COL = "symbol"      # column holding the ticker (HSY / MCD)
SIGNAL_COL = "signal"      # column holding buy / sell / hold
DATE_COL = "ts_utc"        # optional; used to warn about stale signals
SYMBOLS = ["HSY", "MCD"]
LOG_FILE = "alpaca_trade_log.csv"

TARGET_WEIGHT = float(os.getenv("TARGET_WEIGHT", "0.10"))
MAX_ORDER_USD = float(os.getenv("MAX_ORDER_USD", "5000"))
MIN_TRADE_USD = float(os.getenv("MIN_TRADE_USD", "5"))
DRY_RUN = os.getenv("ALPACA_DRY_RUN", "0").lower() in ("1", "true", "yes")

BUY_WORDS = {"buy", "long", "bullish", "enter", "1"}
SELL_WORDS = {"sell", "exit", "flat", "bearish", "close", "-1"}


def load_signals() -> dict:
    """Return {symbol: 'buy' | 'sell' | 'hold'} from the latest row per symbol."""
    if not os.path.exists(SIGNAL_FILE):
        sys.exit(f"ERROR: {SIGNAL_FILE} not found")

    df = pd.read_csv(SIGNAL_FILE)
    missing = [c for c in (SYMBOL_COL, SIGNAL_COL) if c not in df.columns]
    if missing:
        sys.exit(
            f"ERROR: columns {missing} not in {SIGNAL_FILE}. "
            f"Found: {list(df.columns)}. Edit SYMBOL_COL / SIGNAL_COL at the top."
        )

    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce", utc=True)
        df = df.sort_values(DATE_COL)
        newest = df[DATE_COL].max()
        if pd.notna(newest):
            age_days = (pd.Timestamp.now(tz="UTC") - newest).days
            print(f"Newest signal bar: {newest} ({age_days} days old)")
            if age_days > 4:
                print("WARNING: signal data is stale - check fetch_data.py")

    latest = df.groupby(SYMBOL_COL).tail(1)
    out = {}
    for _, row in latest.iterrows():
        sym = str(row[SYMBOL_COL]).upper()
        raw = str(row[SIGNAL_COL]).strip().lower()
        if raw in BUY_WORDS:
            out[sym] = "buy"
        elif raw in SELL_WORDS:
            out[sym] = "sell"
        else:
            out[sym] = "hold"

    # TEST OVERRIDE, e.g. FORCE_SIGNAL="HSY=buy,MCD=hold"
    forced = os.getenv("FORCE_SIGNAL", "").strip()
    if forced:
        for part in forced.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k.strip().upper()] = v.strip().lower()
        print(f"FORCE_SIGNAL active: {forced}")
    return out


def log_trade(row: dict) -> None:
    pd.DataFrame([row]).to_csv(
        LOG_FILE, mode="a", index=False, header=not os.path.exists(LOG_FILE)
    )


def main() -> None:
    key = os.getenv("APCA_API_KEY_ID")
    secret = os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret:
        sys.exit("ERROR: APCA_API_KEY_ID / APCA_API_SECRET_KEY not set")

    client = TradingClient(key, secret, paper=True)  # PAPER ONLY

    account = client.get_account()
    equity = float(account.equity)
    print(f"Account status={account.status} equity=${equity:,.2f} "
          f"cash=${float(account.cash):,.2f} dry_run={DRY_RUN}")

    clock = client.get_clock()
    if not clock.is_open:
        print(f"Market closed; orders will queue for next open ({clock.next_open}).")

    positions = {p.symbol: float(p.market_value) for p in client.get_all_positions()}
    signals = load_signals()
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")

    for sym in SYMBOLS:
        sig = signals.get(sym, "hold")
        held = positions.get(sym, 0.0)
        print(f"{sym}: signal={sig} held=${held:,.2f}")

        action, notional = None, 0.0
        if sig == "buy":
            gap = equity * TARGET_WEIGHT - held
            if gap >= MIN_TRADE_USD:
                action, notional = "buy", round(min(gap, MAX_ORDER_USD), 2)
            else:
                print(f"  No trade: already at/near target (gap ${gap:,.2f})")
        elif sig == "sell":
            if held > 0:
                action, notional = "sell", held
            else:
                print("  No trade: nothing to sell")
        else:
            print("  No trade: hold signal")

        if action is None:
            continue

        print(f"  -> {action.upper()} ${notional:,.2f}" + (" [DRY RUN]" if DRY_RUN else ""))
        order_id = ""
        if not DRY_RUN:
            try:
                if action == "buy":
                    order = client.submit_order(MarketOrderRequest(
                        symbol=sym,
                        notional=notional,
                        side=OrderSide.BUY,
                        time_in_force=TimeInForce.DAY,
                        client_order_id=f"kmeans-{today}-{sym}-buy",
                    ))
                else:
                    order = client.close_position(sym)
                order_id = str(order.id)
                print(f"  Order submitted: {order_id}")
            except APIError as e:
                print(f"  Order rejected/skipped: {e}")
                continue

        log_trade({
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "symbol": sym, "signal": sig, "action": action,
            "notional_usd": notional, "dry_run": DRY_RUN, "order_id": order_id,
        })


if __name__ == "__main__":
    main()
