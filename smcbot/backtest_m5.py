"""اختبار ICT M5 على آخر 55 يوم، بعد سبريد تقريبي."""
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


def run(symbol, h1, h4, m5, since, strict=True):
    trades, used = [], set()
    for end in range(int(m5.index.searchsorted(since)), len(m5)):
        part = m5.iloc[max(0, end - 599):end + 1]
        t = part.index[-1] + pd.Timedelta(minutes=5)
        s = find_setup(symbol, h1[h1.index + pd.Timedelta(hours=1) <= t],
                       h4[h4.index + pd.Timedelta(hours=4) <= t], part, strict)
        if s and s.sweep_time not in used:
            used.add(s.sweep_time)
            trades.append((s, outcome(s, m5.iloc[end + 1:])))
    return trades


def load(ticker):
    import yfinance as yf
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for interval, period, minutes in (("1h", "120d", 60), ("5m", "60d", 5)):
        df = yf.Ticker(ticker).history(period=period, interval=interval)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        df.index = df.index.tz_convert("UTC")
        out.append(closed_only(df, minutes, now))
    return out


def main():
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=55)
    middle = since + pd.Timedelta(days=27.5)
    variants = {"الموقع": False, "نسختنا": True}
    closed = {n: [] for n in variants}
    for symbol, ticker in SYMBOLS.items():
        try:
            h1, m5 = load(ticker)
            h4 = to_h4(h1)
            for name, strict in variants.items():
                for s, r in run(symbol, h1, h4, m5, since, strict):
                    if r is not None and r != "open":
                        closed[name].append((s.time, r, r - spread(symbol) / abs(s.entry - s.sl)))
            print(f"تم {symbol}", flush=True)
        except Exception as e:
            print(f"Error {symbol}: {type(e).__name__}: {e}")
    for name, trades in closed.items():
        for label, part in (("الكل", trades), ("النصف الأول", [x for x in trades if x[0] < middle]),
                            ("النصف الثاني", [x for x in trades if x[0] >= middle])):
            n = len(part)
            wins = sum(r > 0 for _, r, _ in part)
            print(f"المجموع {name} | {label}: صفقات={n} ربح={wins / max(n, 1):.0%} "
                  f"قبل السبريد={sum(r for _, r, _ in part):+.1f}R بعده={sum(x for *_, x in part):+.1f}R")


if __name__ == "__main__":
    main()
