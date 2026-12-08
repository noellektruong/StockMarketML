import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

DATA_FILE = Path("kmeans_clustered_data.csv")
OUTPUT_FILE = Path("daily_signal_history.csv")

STOCKS = ["HSY", "MCD"]

# "strict" = BUY needs individual AND combined mood positive (original behavior)
# "loose"  = BUY needs individual OR combined mood positive (more trades)
BUY_MODE = "loose"

# How old (minutes) a combined mood can be and still be used to fill a blank
MAX_COMBINED_AGE_MIN = 30

# PLUMBING TEST ONLY. Example: {"HSY": "BUY"}. Keep EMPTY when you push to GitHub.
FORCE_SIGNALS = {"HSY": "BUY"}


def main():
    data = pd.read_csv(DATA_FILE)

    required = [
        "symbol",
        "ts_utc",
        "close",
        "individual_mood",
        "combined_mood",
    ]

    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["ts_utc"] = pd.to_datetime(data["ts_utc"], utc=True, errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")

    data = data.dropna(subset=["ts_utc", "close"])
    data = data[data["symbol"].isin(STOCKS)]
    data = data.sort_values("ts_utc")

    combined_lookup = (
        data.dropna(subset=["combined_mood"])
        .drop_duplicates(subset="ts_utc")[["ts_utc", "combined_mood"]]
        .rename(columns={"ts_utc": "combined_ts", "combined_mood": "combined_filled"})
        .sort_values("combined_ts")
    )

    latest = data.groupby("symbol").tail(1).copy().sort_values("ts_utc")
    latest = pd.merge_asof(
        latest.drop(columns=["combined_mood"]),
        combined_lookup,
        left_on="ts_utc",
        right_on="combined_ts",
        direction="backward",
        tolerance=pd.Timedelta(minutes=MAX_COMBINED_AGE_MIN),
    )
    latest["combined_mood"] = latest["combined_filled"].fillna("Unknown")
    latest = latest.reset_index(drop=True)

    for idx, row in latest.iterrows():
        individual = str(row["individual_mood"]).lower()
        combined = str(row["combined_mood"]).lower()

        ind_pos = individual.startswith("positive-return")
        com_pos = combined.startswith("positive-return")

        if BUY_MODE == "strict":
            buy = ind_pos and com_pos
        else:
            buy = ind_pos or com_pos

        sell = individual.startswith("negative-return") or combined.startswith("negative-return")

        if buy and not sell:
            signal = "BUY"
        elif sell and not buy:
            signal = "SELL"
        else:
            signal = "HOLD"

        if row["symbol"] in FORCE_SIGNALS:
            signal = FORCE_SIGNALS[row["symbol"]]
            print(f"*** FORCED TEST SIGNAL for {row['symbol']}: {signal} ***")

        print(
            f"{row['symbol']}: {signal} | "
            f"${row['close']:.2f} | "
            f"{row['individual_mood']} | "
            f"{row['combined_mood']}"
        )

        latest.loc[idx, "signal"] = signal

    latest["recorded_at"] = datetime.now(timezone.utc).isoformat()

    output_columns = required + ["signal", "recorded_at"]
    latest = latest[output_columns]

    if OUTPUT_FILE.exists():
        old = pd.read_csv(OUTPUT_FILE)
        combined_data = pd.concat([old, latest], ignore_index=True)
    else:
        combined_data = latest

    combined_data = combined_data.drop_duplicates(
        subset=["symbol", "ts_utc"],
        keep="last",
    )

    combined_data.to_csv(OUTPUT_FILE, index=False)

    print("\nSignal history saved:", OUTPUT_FILE)
    print("Total recorded signals:", len(combined_data))


if __name__ == "__main__":
    main()
