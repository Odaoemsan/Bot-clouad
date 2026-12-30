import pandas as pd

# الأزواج الـ28 بين العملات الثماني الرئيسية + الذهب.
# الذهب من عقود GC=F، وسعره يختلف عن XAUUSD عند الوسيط.
SYMBOLS = {s: f"{s}=X" for s in (
    "EURUSD GBPUSD AUDUSD NZDUSD USDCAD USDCHF USDJPY "
    "EURGBP EURAUD EURNZD EURCAD EURCHF EURJPY "
    "GBPAUD GBPNZD GBPCAD GBPCHF GBPJPY "
    "AUDNZD AUDCAD AUDCHF AUDJPY NZDCAD NZDCHF NZDJPY "
    "CADCHF CADJPY CHFJPY").split()}
SYMBOLS["GOLD"] = "GC=F"


def closed_only(df, minutes, now):
    """نحذف الشمعة التي لم تغلق بعد."""
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def to_h4(h1):
    return h1.resample("4h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()


def load(ticker, m5_period="14d"):
    import yfinance as yf
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for interval, period, minutes in (("1h", "120d", 60), ("5m", m5_period, 5)):
        df = yf.Ticker(ticker).history(period=period, interval=interval)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        df.index = df.index.tz_convert("UTC")
        out.append(closed_only(df, minutes, now))
    return out


# سبريد تقريبي مفترض
PIPS = {"EURUSD": 1.0, "GBPUSD": 1.3, "USDJPY": 1.1, "AUDUSD": 1.2, "USDCHF": 1.5,
        "USDCAD": 1.7, "NZDUSD": 1.8}


def spread(symbol):
    if symbol == "GOLD":
        return 0.35
    return PIPS.get(symbol, 2.5) * (0.01 if "JPY" in symbol else 0.0001)
