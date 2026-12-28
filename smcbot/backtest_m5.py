"""اختبار ICT M5 على آخر 7 أيام، بعد سبريد تقريبي."""
import pandas as pd

from .backtest import spread
from .data import SYMBOLS, closed_only, to_h4
from .ict import EXPIRY, find_setup


def outcome(s, future):
    """R قبل السبريد، أو None إذا أُلغي الأمر، أو 'open' إذا لم تُغلق الصفقة."""
    side = 1 if s.side == "buy" else -1
    filled = False
    for n, (hi, lo) in enumerate(zip(future["High"], future["Low"])):
        worst, best = (lo, hi) if side == 1 else (hi, lo)
        if not filled:
            if n >= EXPIRY:
                return None
            if (s.entry - worst) * side < 0:
                if (best - s.tp) * side >= 0:
                    return None          # وصل الهدف قبل التفعيل
                continue
            filled = True
            if (s.sl - worst) * side >= 0:
                return -1.0
            continue
        if (s.sl - worst) * side >= 0:
            return -1.0
        if (best - s.tp) * side >= 0:
            return s.rr
    return "open" if filled else None


def run(symbol, h1, h4, m5, since):
    trades, used = [], set()
    for end in range(int(m5.index.searchsorted(since)), len(m5)):
        part = m5.iloc[max(0, end - 599):end + 1]
        t = part.index[-1] + pd.Timedelta(minutes=5)
        s = find_setup(symbol, h1[h1.index + pd.Timedelta(hours=1) <= t],
                       h4[h4.index + pd.Timedelta(hours=4) <= t], part)
        if s and s.sweep_time not in used:
            used.add(s.sweep_time)
            trades.append((s, outcome(s, m5.iloc[end + 1:])))
    return trades


def load(ticker):
    import yfinance as yf
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for interval, period, minutes in (("1h", "120d", 60), ("5m", "14d", 5)):
        df = yf.Ticker(ticker).history(period=period, interval=interval)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        df.index = df.index.tz_convert("UTC")
        out.append(closed_only(df, minutes, now))
    return out


def main():
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)
    closed, cancelled, still = [], 0, 0
    for symbol, ticker in SYMBOLS.items():
        try:
            h1, m5 = load(ticker)
            for s, r in run(symbol, h1, to_h4(h1), m5, since):
                if r is None:
                    cancelled += 1
                elif r == "open":
                    still += 1
                else:
                    net = r - spread(symbol) / abs(s.entry - s.sl)
                    closed.append(net)
                    print(f"صفقة {symbol} {s.side} {s.time:%m-%d %H:%M} النتيجة {net:+.2f}R")
        except Exception as e:
            print(f"Error {symbol}: {type(e).__name__}: {e}")
    wins = sum(x > 0 for x in closed)
    print(f"المجموع: صفقات={len(closed)} رابحة={wins} صافي={sum(closed):+.1f}R "
          f"ملغاة={cancelled} مفتوحة={still}")


if __name__ == "__main__":
    main()
