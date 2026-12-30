"""اختبار SMC متعددة الفريمات: اتجاه D1+H4، منطقة H4/H1، دخول M15."""
import pandas as pd

from .data import SYMBOLS, closed_only, spread
from .ict import Setup, liquidity
from .structure import SWING, structure, swings

SWEEP_WINDOW = 20
EXPIRY = 32          # 8 ساعات لتفعيل الأمر
MIN_RR = 2.0
AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}


def zones(df, side):
    """Order Blocks لحركة كسرت الهيكل وتركت FVG ولم تُكسر بإغلاق."""
    o, h, l, c = (df[x].to_numpy() for x in AGG)
    out = []
    for e in structure(df):
        if e.side != side:
            continue
        ob = next((i for i in range(e.i - 1, max(e.i - 15, -1), -1)
                   if (o[i] - c[i]) * side > 0), None)
        if ob is None:
            continue
        gap = any((l[i] > h[i - 2]) if side == 1 else (h[i] < l[i - 2])
                  for i in range(ob + 2, e.i + 1))
        far = l[ob] if side == 1 else h[ob]
        if gap and all((c[i] - far) * side >= 0 for i in range(ob + 1, len(df))):
            out.append((float(l[ob]), float(h[ob])))
    return out


def bias(d1, h4):
    a, b = structure(d1), structure(h4)
    return a[-1].side if a and b and a[-1].side == b[-1].side else 0


def find_setup(symbol, side, areas, h1, m15, need_zone=True, stop=None, mode="d"):
    last = len(m15) - 1
    if not any(e.i == last and e.side == side and e.kind == "CHoCH" for e in structure(m15)):
        return None
    o, h, l, c = (m15[x].to_numpy() for x in AGG)
    highs, lows = swings(m15)
    pivots, wick = (lows, l) if side == 1 else (highs, h)
    sweep = None
    for i in range(last - 1, max(last - SWEEP_WINDOW, 2), -1):
        prior = [p for p in pivots if p + SWING < i]
        if prior and (wick[prior[-1]] - wick[i]) * side > 0 and (c[i] - wick[prior[-1]]) * side > 0:
            sweep = i
            break
    if sweep is None or any((wick[sweep] - wick[i]) * side > 0 for i in range(sweep + 1, last + 1)):
        return None
    if need_zone and not any(l[sweep] <= top and h[sweep] >= bottom for bottom, top in areas):
        return None

    # الدخول: أول مستوى يعود إليه السعر من FVG أو Order Block
    ob = next((i for i in range(last - 1, sweep - 1, -1) if (o[i] - c[i]) * side > 0), sweep)
    levels = [float(h[ob] if side == 1 else l[ob])]
    levels += [float(l[i] if side == 1 else h[i]) for i in range(sweep + 2, last + 1)
               if ((l[i] > h[i - 2]) if side == 1 else (h[i] < l[i - 2]))]
    sl = float(wick[sweep])
    if mode != "d":
        extreme = float(h[sweep:last + 1].max() if side == 1 else l[sweep:last + 1].min())
        half = (extreme + sl) / 2
        deep = extreme - 0.6 * (extreme - sl)
        if mode == "premium":      # FVG/OB بعمق أكثر من 50% فقط، وإلا تراجع 60%
            levels = [x for x in levels if (half - x) * side > 0] or [deep]
        else:                      # الأقرب من FVG أو OB أو تراجع 60%
            levels.append(deep)
    valid = [x for x in levels if (c[last] - x) * side >= 0 and (x - sl) * side > 0]
    if not valid:
        return None
    entry = max(valid) if side == 1 else min(valid)
    sl -= (entry - sl) * 0.1
    risk = (entry - sl) * side
    if stop:                      # وقف ثابت وهدف ضعفه
        return Setup(symbol, "buy" if side == 1 else "sell", entry, entry - side * stop,
                     entry + side * 2 * stop, m15.index[last], m15.index[sweep])
    targets = [x for x in liquidity(h1, m15, side) if (x - entry) * side > 0]
    if not targets:
        return None
    tp = min(targets) if side == 1 else max(targets)
    if (tp - entry) * side < MIN_RR * risk:
        return None
    return Setup(symbol, "buy" if side == 1 else "sell", entry, sl, tp,
                 m15.index[last], m15.index[sweep])


def outcome(s, future):
    side = 1 if s.side == "buy" else -1
    filled = False
    for n, (hi, lo) in enumerate(zip(future["High"], future["Low"])):
        worst, best = (lo, hi) if side == 1 else (hi, lo)
        if not filled:
            if n >= EXPIRY:
                return None
            if (s.entry - worst) * side < 0:
                if (best - s.tp) * side >= 0:
                    return None
                continue
            filled = True
            if (s.sl - worst) * side >= 0:
                return -1.0
            continue
        if (s.sl - worst) * side >= 0:
            return -1.0
        if (best - s.tp) * side >= 0:
            return s.rr
    return None


def run(symbol, h1, m15, since, need_zone=True, use_d1=True, stop=None, mode="d"):
    h4 = h1.resample("4h").agg(AGG).dropna()
    d1 = h1.resample("1D").agg(AGG).dropna()
    trades, used, cache = [], set(), {}
    for end in range(max(int(m15.index.searchsorted(since)), 100), len(m15)):
        t = m15.index[end] + pd.Timedelta(minutes=15)
        key = t.floor("1h")
        if key not in cache:
            a = closed_only(h1, 60, key).iloc[-300:]
            b = closed_only(h4, 240, key).iloc[-200:]
            side = bias(closed_only(d1, 1440, key).iloc[-120:] if use_d1 else b, b)
            cache[key] = (side, a, zones(b, side) + zones(a, side) if side and need_zone else [])
        side, a, areas = cache[key]
        if not side or (need_zone and not areas):
            continue
        s = find_setup(symbol, side, areas, a, m15.iloc[max(0, end - 399):end + 1], need_zone, stop, mode)
        if s and s.sweep_time not in used:
            used.add(s.sweep_time)
            r = outcome(s, m15.iloc[end + 1:])
            if r is not None:
                trades.append((s, r))
    return trades


def load(ticker):
    import yfinance as yf
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for interval, period, minutes in (("1h", "300d", 60), ("15m", "60d", 15)):
        df = yf.Ticker(ticker).history(period=period, interval=interval)
        df = df[list(AGG)].dropna()
        df.index = df.index.tz_convert("UTC")
        out.append(closed_only(df, minutes, now))
    return out


VARIANTS = {
    "د الحالي": dict(need_zone=False, use_d1=False),
    "د بريميوم فقط": dict(need_zone=False, use_d1=False, mode="premium"),
    "د الأقرب من الثلاثة": dict(need_zone=False, use_d1=False, mode="nearest"),
}


def report(label, trades):
    n = len(trades)
    wins = sum(r > 0 for _, r, _ in trades)
    print(f"المجموع {label}: صفقات={n} ربح={wins / max(n, 1):.0%} "
          f"بدون سبريد={sum(r for _, r, _ in trades):+.1f}R مع السبريد={sum(x for *_, x in trades):+.1f}R")


def main():
    now = pd.Timestamp.now(tz="UTC")
    since = now - pd.Timedelta(days=60)
    trades, firsts = {n: [] for n in VARIANTS}, []
    for symbol, ticker in SYMBOLS.items():
        try:
            h1, m15 = load(ticker)
            firsts.append(m15.index[0])
            stop = 40 * (0.1 if symbol == "GOLD" else 0.01 if "JPY" in symbol else 0.0001)
            for name, options in VARIANTS.items():
                trades[name] += [(s.time, r, r - spread(symbol) / stop)
                                 for s, r in run(symbol, h1, m15, since, stop=stop, **options)]
            print(f"تم {symbol}", flush=True)
        except Exception as e:
            print(f"Error {symbol}: {type(e).__name__}: {e}")
    start = max(min(firsts), since)
    middle = start + (now - start) / 2
    for name, part in trades.items():
        report(f"{name} | الكل", part)
        report(f"{name} | النصف الأول", [x for x in part if x[0] < middle])
        report(f"{name} | النصف الثاني", [x for x in part if x[0] >= middle])


if __name__ == "__main__":
    main()
