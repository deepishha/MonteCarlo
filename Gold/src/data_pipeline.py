import pandas as pd
import numpy as np
import yfinance as yf


def fetch_gold_data(start="2000-08-30", end="2026-12-31"):
    # Download symbols
    # Note: 'NPR=X' may have some gaps in early 2000s; 'ffill' handles this.
    data = yf.download(["GC=F", "NPR=X"], start=start, end=end)['Close']

    # Rename for clarity
    df = data.rename(columns={'GC=F': 'Gold_USD', 'NPR=X': 'NPR_Rate'})

    # 1 Troy Ounce = 31.1034768 grams. 1 Tola = 11.6638 grams.
    tola_conversion = 11.6638 / 31.1034768

    # Calculate NPR Price per Tola
    df['Price_NPR'] = df['Gold_USD'] * df['NPR_Rate'] * tola_conversion

    # Forward fill gaps (weekends/holidays) and drop any remaining NaNs
    # Since NPR=X might start later than GC=F, dropna() removes the leading NaNs
    df = df.ffill().dropna()

    return df[['Price_NPR']]


def preprocess_data(df):
    df = df.copy()
    df['Log_Return'] = np.log(df['Price_NPR'] / df['Price_NPR'].shift(1))
    return df.dropna()


def main():
    # Setting start to the absolute earliest for Gold Futures
    start_date = "2000-08-30"
    # Setting end to the end of 2026 (yfinance will fetch up to "today")
    end_date = "2026-12-31"

    try:
        print(f"Fetching data from {start_date} to {end_date}...")
        df = fetch_gold_data(start_date, end_date)

        if df.empty:
            print("No data found. Please check your internet or tickers.")
            return

        df = preprocess_data(df)

        print("--- Data Pipeline Success ---")
        print(f"Earliest Record: {df.index.min()}")
        print(f"Latest Record:   {df.index.max()}")
        print(f"Total Trading Days: {len(df)}")
        print("\n all rows:")
        print(df)

    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()