
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

DATA_FILE = Path("kmeans_clustered_data.csv")
OUTPUT_FILE = Path("daily_signal_history.csv")

STOCKS = ["HSY", "MCD"]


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

    data["ts_utc"] = pd.to_datetime(
        data["ts_utc"], utc=True, errors="coerce"
    )
    data["close"] = pd.to_numeric(data["close"], errors="coerce")

    data = data.dropna(subset=["ts_utc", "close"])
    data = data[data["symbol"].isin(STOCKS)]
    data = data.sort_values("ts_utc")

    latest = data.groupby("symbol").tail(1).copy()

    for _, row in latest.iterrows():
        individual = str(row["individual_mood"]).lower()
        combined = str(row["combined_mood"]).lower()

        if (
            individual.startswith("positive-return")
            and combined.startswith("positive-return")
        ):
            signal = "BUY"
        elif (
            individual.startswith("negative-return")
            or combined.startswith("negative-return")
        ):
            signal = "SELL"
        else:
            signal = "HOLD"

        print(
            f"{row['symbol']}: {signal} | "
            f"${row['close']:.2f} | "
            f"{row['individual_mood']} | "
            f"{row['combined_mood']}"
        )

        latest.loc[row.name, "signal"] = signal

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
