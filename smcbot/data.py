import pandas as pd

# 15 زوج + الذهب. الذهب من عقود GC=F، وسعره يختلف عن XAUUSD عند الوسيط.
SYMBOLS = {s: f"{s}=X" for s in (
    "EURUSD GBPUSD USDJPY USDCHF AUDUSD USDCAD NZDUSD EURGBP "
    "EURJPY GBPJPY AUDJPY EURAUD EURCHF GBPCHF CADJPY").split()}
SYMBOLS["GOLD"] = "GC=F"


def closed_only(df, minutes, now):
    """نحذف الشمعة التي لم تغلق بعد."""
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def to_h4(h1):
    return h1.resample("4h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()


def load(ticker, m15_period="10d"):
    import yfinance as yf
    out = []
    for interval, period in (("1h", "120d"), ("15m", m15_period)):
        df = yf.Ticker(ticker).history(period=period, interval=interval)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        df.index = df.index.tz_convert("UTC")
        out.append(df)
    now = pd.Timestamp.now(tz="UTC")
    h1, m15 = closed_only(out[0], 60, now), closed_only(out[1], 15, now)
    return h1, m15
