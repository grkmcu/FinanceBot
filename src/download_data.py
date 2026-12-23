import yfinance as yf
from pathlib import Path

Path("data").mkdir(exist_ok=True)

df = yf.download("SPY", start="2005-01-01", auto_adjust=True, progress=False)
df.columns = df.columns.get_level_values(0)  # flatten columns if needed
df.to_parquet("data/SPY.parquet")

print(df.tail())
print(f"\nRows: {len(df)}  |  From {df.index[0].date()} to {df.index[-1].date()}")