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


# سبريد تقريبي مفترض
PIPS = {"EURUSD": 1.0, "GBPUSD": 1.3, "USDJPY": 1.1, "AUDUSD": 1.2, "USDCHF": 1.5,
        "USDCAD": 1.7, "NZDUSD": 1.8}
VARIANTS = {
    "القديمة": dict(session=False, fvg_fib=False, zone=False),
    "+الجلسات": dict(session=True, fvg_fib=False, zone=False),
    "+FVG و60%": dict(session=True, fvg_fib=True, zone=False),
    "+منطقة H4": dict(session=True, fvg_fib=True, zone=True),
}


def spread(symbol):
    if symbol == "GOLD":
        return 0.35
    return PIPS.get(symbol, 2.5) * (0.01 if "JPY" in symbol else 0.0001)


def run(symbol, h4, m15, window=400, **options):
    """قائمة (وقت الإشارة، النتيجة بعد السبريد)."""
    results = []
    for end in range(100, len(m15)):
        part = m15.iloc[max(0, end - window):end]
        t = part.index[-1] + pd.Timedelta(minutes=15)
        s = find_signal(symbol, h4[h4.index + pd.Timedelta(hours=4) <= t], part, **options)
        if s:
            r = outcome(s, m15.iloc[end:])
            if r is not None:
                results.append((s.time, r - spread(symbol) / abs(s.entry - s.sl)))
    return results


def report(name, r):
    if not r:
        print(f"{name}: لا صفقات")
        return
    print(f"{name}: صفقات={len(r)} ربح={sum(x > 0 for x in r) / len(r):.0%} "
          f"صافي={sum(r):+.1f}R متوسط={sum(r) / len(r):+.2f}R")


if __name__ == "__main__":
    totals = {name: [] for name in VARIANTS}
    spans = []
    for symbol, ticker in SYMBOLS.items():
        try:
            h1, m15 = load(ticker, m15_period="60d")
            spans += [m15.index[0], m15.index[-1]]
            for name, options in VARIANTS.items():
                totals[name] += run(symbol, to_h4(h1), m15, **options)
        except Exception as e:
            print(f"{symbol}: {type(e).__name__}: {e}")
    middle = min(spans) + (max(spans) - min(spans)) / 2
    for name, trades in totals.items():
        report(f"{name} | الكل", [r for _, r in trades])
        report(f"{name} | النصف الأول", [r for t, r in trades if t < middle])
        report(f"{name} | النصف الثاني", [r for t, r in trades if t >= middle])
