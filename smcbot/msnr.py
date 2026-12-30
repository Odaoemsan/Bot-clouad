"""اختبار SNR الماليزي (حسب دليل Keenbase) ومقارنته بالنمط د.
تعريفات أضفناها لأن الدليل لا يحددها: التأكيد = كسر هيكل على الفريم الصغير خلال 3 شموع كبيرة،
ولا نرسم مستويات Gap و OCL."""
import pandas as pd

from .data import SYMBOLS, closed_only, spread
from .smc_mtf import AGG, load as load_m15, run as run_d
from .structure import structure

MIN_RR = 1.5
TIME_LIMIT = 200
MIN = pd.Timedelta(minutes=1)


def levels(df):
    """يعيد (التفاعلات، المستويات الطازجة عند إغلاق كل شمعة). side: 1 دعم، -1 مقاومة."""
    o, h, l, c = (df[x].to_numpy() for x in AGG)
    live, reactions, fresh = [], [], []
    for i in range(len(df)):
        for x in live:
            price, side, new = x
            if (c[i] - price) * side < 0:            # إغلاق عبر المستوى: ينقلب ويعود طازجاً
                x[1], x[2] = -side, True
            elif new and ((l[i] if side == 1 else h[i]) - price) * side <= 0:
                x[2] = False
                reactions.append((i, side))
        if i:
            prev, cur = c[i - 1] - o[i - 1], c[i] - o[i]
            if prev * cur < 0:
                live.append([float(c[i - 1]), 1 if cur > 0 else -1, True])
                live = live[-150:]
        fresh.append([(p, s) for p, s, new in live if new])
    return reactions, fresh


def turns(high, hmin, low, lmin):
    """لحظات انقلاب الصف: (وقت المعرفة، الاتجاه، فهرس شمعة التفاعل)."""
    reactions, fresh = levels(high)
    events = [(low.index[e.i] + lmin * MIN, e.side) for e in structure(low)]
    out = []
    for i, side in reactions:
        start, end = high.index[i], high.index[i] + hmin * MIN
        first = next((t for t, s in events if s == side and start < t <= end + 3 * hmin * MIN), None)
        if first is not None:
            out.append((max(first, end), side, i))
    return sorted(out), fresh


def run(symbol, h1, m30, since):
    h4 = h1.resample("4h").agg(AGG).dropna()
    d1 = h1.resample("1D").agg(AGG).dropna()
    daily, d_fresh = turns(d1, 1440, h1, 60)
    four, h_fresh = turns(h4, 240, m30, 30)
    _, one_fresh = levels(h1)
    o, h, l, c = (m30[x].to_numpy() for x in AGG)
    prev = m30["Close"].shift()
    atr = pd.concat([m30.High - m30.Low, (m30.High - prev).abs(), (m30.Low - prev).abs()],
                    axis=1).max(axis=1).rolling(14).mean().to_numpy()
    trades = []
    for t, side, i in four:
        n = int(m30.index.searchsorted(t - 30 * MIN, side="right")) - 1
        if t < since or n < 14 or n >= len(m30) - 1 or t - (m30.index[n] + 30 * MIN) > pd.Timedelta(hours=1):
            continue
        row = [s for when, s, _ in daily if when <= t]
        if not row or row[-1] != side:
            continue
        a = int(m30.index.searchsorted(h4.index[i]))
        entry = c[n]
        sl = (l[a:n + 1].min() if side == 1 else h[a:n + 1].max()) - side * atr[n] / 10
        risk = (entry - sl) * side
        if not risk > 0:
            continue
        targets = []
        for fresh, frame, minutes in ((h_fresh, h4, 240), (d_fresh, d1, 1440), (one_fresh, h1, 60)):
            k = int(frame.index.searchsorted(t - minutes * MIN, side="right")) - 1
            targets = [p for p, _ in fresh[k] if (p - entry) * side > 0]
            if targets:
                break
        if not targets:
            continue
        tp = min(targets) if side == 1 else max(targets)
        rr = (tp - entry) * side / risk
        if rr < MIN_RR:
            continue
        r = None
        for j in range(n + 1, min(n + 1 + TIME_LIMIT, len(m30))):
            if ((l[j] if side == 1 else h[j]) - sl) * side <= 0:
                r = -1.0
                break
            if ((h[j] if side == 1 else l[j]) - tp) * side >= 0:
                r = rr
                break
        else:
            if len(m30) > n + TIME_LIMIT:
                r = (c[n + TIME_LIMIT] - entry) * side / risk
        if r is not None:
            trades.append((t, r, r - spread(symbol) / risk))
    return trades


def load_m30(ticker):
    import yfinance as yf
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for interval, period, minutes in (("1h", "700d", 60), ("30m", "60d", 30)):
        df = yf.Ticker(ticker).history(period=period, interval=interval)
        df = df[list(AGG)].dropna()
        df.index = df.index.tz_convert("UTC")
        out.append(closed_only(df, minutes, now))
    return out


def report(label, trades):
    n = len(trades)
    wins = sum(r > 0 for _, r, _ in trades)
    print(f"المجموع {label}: صفقات={n} ربح={wins / max(n, 1):.0%} "
          f"بدون سبريد={sum(r for _, r, _ in trades):+.1f}R مع السبريد={sum(x for *_, x in trades):+.1f}R")


def main():
    now = pd.Timestamp.now(tz="UTC")
    data, starts = {}, []
    for symbol, ticker in SYMBOLS.items():
        try:
            data[symbol] = (load_m30(ticker), load_m15(ticker))
            (_, m30), (_, m15) = data[symbol]
            starts.append(max(m30.index[0] + pd.Timedelta(days=2), m15.index[0]))
        except Exception as e:
            print(f"Error {symbol}: {type(e).__name__}: {e}")
    since = max(starts)
    all_trades = {"SNR": [], "النمط د": []}
    for symbol, ((h1, m30), (h1d, m15)) in data.items():
        try:
            all_trades["SNR"] += run(symbol, h1, m30, since)
            stop = 40 * (0.1 if symbol == "GOLD" else 0.01 if "JPY" in symbol else 0.0001)
            all_trades["النمط د"] += [
                (s.time, r, r - spread(symbol) / stop)
                for s, r in run_d(symbol, h1d, m15, since, need_zone=False, use_d1=False, stop=stop)]
            print(f"تم {symbol}", flush=True)
        except Exception as e:
            print(f"Error {symbol}: {type(e).__name__}: {e}")
    middle = since + (now - since) / 2
    print(f"المجموع من {since:%Y-%m-%d}")
    for name, part in all_trades.items():
        report(f"{name} | الكل", part)
        report(f"{name} | النصف الأول", [x for x in part if x[0] < middle])
        report(f"{name} | النصف الثاني", [x for x in part if x[0] >= middle])


if __name__ == "__main__":
    main()
