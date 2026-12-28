"""اختبار تاريخي مبسط على آخر ~60 يوم (حد بيانات 15 دقيقة). النتائج بوحدة R وبدون سبريد."""
import pandas as pd

from .data import SYMBOLS, load, to_h4
from .strategy import RR, find_signal

EXPIRY = 32   # يلغى الأمر المعلق إن لم يتفعل خلال 8 ساعات


def outcome(sig, future):
    side = 1 if sig.side == "buy" else -1
    filled = False
    for n, (hi, lo) in enumerate(zip(future["High"], future["Low"])):
        worst, best = (lo, hi) if side == 1 else (hi, lo)
        if not filled:
            if (sig.entry - worst) * side < 0:
                if n >= EXPIRY:
                    return None
                continue
            filled = True
            if (sig.sl - worst) * side >= 0:
                return -1.0
            continue          # لا نحسب الربح بنفس شمعة التفعيل
        if (sig.sl - worst) * side >= 0:
            return -1.0
        if (best - sig.tp) * side >= 0:
            return RR
    return None


def run(symbol, h4, m15, window=400):
    results = []
    for end in range(100, len(m15)):
        part = m15.iloc[max(0, end - window):end]
        t = part.index[-1] + pd.Timedelta(minutes=15)
        s = find_signal(symbol, h4[h4.index + pd.Timedelta(hours=4) <= t].iloc[-200:], part)
        if s:
            r = outcome(s, m15.iloc[end:])
            if r is not None:
                results.append(r)
    return results


def report(name, r):
    if not r:
        print(f"{name}: لا صفقات")
        return
    print(f"{name}: صفقات={len(r)} ربح={sum(x > 0 for x in r) / len(r):.0%} صافي={sum(r):+.1f}R")


if __name__ == "__main__":
    total = []
    for symbol, ticker in SYMBOLS.items():
        try:
            h1, m15 = load(ticker, m15_period="60d")
            r = run(symbol, to_h4(h1), m15)
            report(symbol, r)
            total += r
        except Exception as e:
            print(f"{symbol}: {type(e).__name__}: {e}")
    report("المجموع", total)
