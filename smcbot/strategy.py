"""استراتيجية SMC بدون مؤشرات: اتجاه H4 ثم على M15 سحب سيولة + CHoCH + دخول من Order Block."""
from dataclasses import dataclass

import pandas as pd

SWING = 2            # عدد الشموع على كل جهة لتأكيد القمة/القاع
SWEEP_WINDOW = 20    # أقصى عدد شموع M15 بين السحب والكسر
RR = 2.0             # الهدف = ضعفي المخاطرة
FIB = 0.6            # عمق التراجع من الحركة
SESSIONS = ((7, 10), (13, 16))   # لندن ونيويورك بتوقيت UTC


@dataclass
class Event:
    i: int           # شمعة الكسر
    kind: str        # BOS أو CHoCH
    side: int        # 1 صاعد، -1 هابط


@dataclass
class Signal:
    symbol: str
    side: str        # buy / sell
    entry: float
    sl: float
    tp: float
    time: pd.Timestamp

    @property
    def key(self):
        return f"{self.symbol}|{self.side}|{self.time.isoformat()}"


def swings(df):
    """قائمتا (فهرس القمة) و(فهرس القاع). القمة لا تُعتمد إلا بعد SWING شموع."""
    h, l = df["High"].to_numpy(), df["Low"].to_numpy()
    highs, lows = [], []
    for i in range(SWING, len(df) - SWING):
        left, right = range(i - SWING, i), range(i + 1, i + SWING + 1)
        if all(h[i] > h[j] for j in left) and all(h[i] >= h[j] for j in right):
            highs.append(i)
        if all(l[i] < l[j] for j in left) and all(l[i] <= l[j] for j in right):
            lows.append(i)
    return highs, lows


def structure(df):
    """كسر الهيكل بالإغلاق: مع الاتجاه = BOS، وعكسه = CHoCH."""
    h, l, c = (df[x].to_numpy() for x in ("High", "Low", "Close"))
    highs, lows = map(set, swings(df))
    events, trend, top, bottom = [], 0, None, None
    for i in range(len(df)):
        p = i - SWING                      # القمة/القاع التي تأكدت الآن
        if p in highs:
            top = h[p]
        if p in lows:
            bottom = l[p]
        for side, level in ((1, top), (-1, bottom)):
            if level is not None and (c[i] - level) * side > 0:
                events.append(Event(i, "CHoCH" if trend == -side else "BOS", side))
                trend = side
                if side == 1:
                    top = None
                else:
                    bottom = None
    return events


def in_session(t):
    return any(a <= t.hour < b for a, b in SESSIONS)


def h4_zones(h4, side):
    """مناطق H4 القوية: Order Block لحركة كسرت الهيكل وتركت FVG ولم تُكسر بإغلاق."""
    o, h, l, c = (h4[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    zones = []
    for e in structure(h4):
        if e.side != side:
            continue
        ob = next((i for i in range(e.i - 1, max(e.i - 15, -1), -1)
                   if (o[i] - c[i]) * side > 0), None)
        if ob is None:
            continue
        gap = any((l[i] > h[i - 2]) if side == 1 else (h[i] < l[i - 2])
                  for i in range(ob + 2, e.i + 1))
        far = l[ob] if side == 1 else h[ob]
        if gap and all((c[i] - far) * side >= 0 for i in range(ob + 1, len(h4))):
            zones.append((float(l[ob]), float(h[ob])))
    return zones


def find_signal(symbol, h4, m15, session=True, fvg_fib=True, zone=True):
    """إشارة إذا كانت آخر شمعة M15 مغلقة هي شمعة CHoCH مكتملة الشروط، وإلا None."""
    if session and not in_session(m15.index[-1] + pd.Timedelta(minutes=15)):
        return None
    h4 = h4.iloc[-200:]
    bias = structure(h4)
    if not bias:
        return None
    side = bias[-1].side

    last = len(m15) - 1
    if not any(e.i == last and e.side == side and e.kind == "CHoCH" for e in structure(m15)):
        return None

    o, h, l, c = (m15[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    highs, lows = swings(m15)
    pivots, wick = (lows, l) if side == 1 else (highs, h)

    # سحب السيولة: ذيل يتجاوز قاع/قمة سابقة ثم إغلاق يعود للداخل
    sweep = None
    for i in range(last - 1, max(last - SWEEP_WINDOW, 0), -1):
        prior = [p for p in pivots if p + SWING < i]
        if not prior:
            continue
        level = wick[prior[-1]]
        if (level - wick[i]) * side > 0 and (c[i] - level) * side > 0:
            sweep = i
            break
    if sweep is None:
        return None
    # إذا انكسر ذيل السحب بعده فالفكرة ملغية
    if any((wick[sweep] - wick[i]) * side > 0 for i in range(sweep + 1, last + 1)):
        return None

    # السحب يجب أن يلمس منطقة H4 قوية
    if zone and not any(l[sweep] <= top and h[sweep] >= bottom
                        for bottom, top in h4_zones(h4, side)):
        return None

    # Order Block: آخر شمعة معاكسة قبل الاندفاع
    ob = next((i for i in range(last - 1, sweep - 1, -1) if (o[i] - c[i]) * side > 0), sweep)
    entry = float(h[ob] if side == 1 else l[ob])
    sl = float(wick[sweep])
    if fvg_fib:
        # نضيف حافة كل FVG وتراجع 60%، ونختار أول مستوى يصله السعر
        levels = [entry]
        levels += [float(l[i] if side == 1 else h[i]) for i in range(sweep + 2, last + 1)
                   if ((l[i] > h[i - 2]) if side == 1 else (h[i] < l[i - 2]))]
        extreme = h[sweep:last + 1].max() if side == 1 else l[sweep:last + 1].min()
        levels.append(float(extreme - FIB * (extreme - sl)))
        valid = [x for x in levels if (c[last] - x) * side >= 0 and (x - sl) * side > 0]
        if not valid:
            return None
        entry = max(valid) if side == 1 else min(valid)
    risk = (entry - sl) * side
    if risk <= 0 or (c[last] - entry) * side < 0:
        return None
    sl -= side * risk * 0.1                # هامش صغير للسبريد
    risk = (entry - sl) * side
    return Signal(symbol, "buy" if side == 1 else "sell", entry, sl,
                  entry + side * RR * risk, m15.index[last])
