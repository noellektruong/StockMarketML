import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from sklearn.linear_model import LinearRegression

DATA_FILE = Path("alpaca_hsy_mcd.csv")
OUTPUT_FILE = Path("regression_signal_history.csv")
STOCKS = ["HSY", "MCD"]
FEATURES = ["close", "volume", "price_range"]
TRAIN_RATIO = 0.8
# BUY if predicted next-bar move is above this %, SELL if below the negative
THRESHOLD_PCT = 0.003


def main():
    data = pd.read_csv(DATA_FILE)
    data["ts_utc"] = pd.to_datetime(data["ts_utc"], utc=True, errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["ts_utc", "high", "low", "close", "volume"])
    data = data[data["symbol"].isin(STOCKS)].sort_values(["symbol", "ts_utc"])
    data["price_range"] = data["high"] - data["low"]
    data["future_close"] = data.groupby("symbol")["close"].shift(-1)

    rows = []
    for stock in STOCKS:
        d = data[data["symbol"] == stock].reset_index(drop=True)
        labeled = d.dropna(subset=["future_close"])
        split = int(len(labeled) * TRAIN_RATIO)
        train, test = labeled.iloc[:split], labeled.iloc[split:]

        model = LinearRegression().fit(train[FEATURES], train["future_close"])

        test_pred = model.predict(test[FEATURES])
        actual_up = (test["future_close"] - test["close"]) > 0
        pred_up = (test_pred - test["close"]) > 0
        print(f"{stock}: directional accuracy on held-out data = {(actual_up == pred_up).mean():.1%}")

        latest = d.iloc[[-1]]
        close = float(latest["close"].iloc[0])
        pred = float(model.predict(latest[FEATURES])[0])
        pred_ret = (pred - close) / close * 100

        if pred_ret > THRESHOLD_PCT:
            signal = "BUY"
        elif pred_ret < -THRESHOLD_PCT:
            signal = "SELL"
        else:
            signal = "HOLD"

        print(f"{stock}: {signal} | ${close:.2f} | predicted next close ${pred:.2f} ({pred_ret:+.3f}%)")
        rows.append({
            "symbol": stock,
            "ts_utc": latest["ts_utc"].iloc[0],
            "close": close,
            "predicted_close": pred,
            "predicted_return_pct": pred_ret,
            "signal": signal,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        })

    new = pd.DataFrame(rows)
    if OUTPUT_FILE.exists():
        new = pd.concat([pd.read_csv(OUTPUT_FILE), new], ignore_index=True)
    new = new.drop_duplicates(subset=["symbol", "ts_utc"], keep="last")
    new.to_csv(OUTPUT_FILE, index=False)
    print("Saved:", OUTPUT_FILE, "| total rows:", len(new))


if __name__ == "__main__":
    main()
