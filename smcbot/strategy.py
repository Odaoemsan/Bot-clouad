"""استراتيجية SMC بدون مؤشرات: اتجاه H4 ثم على M15 سحب سيولة + CHoCH + دخول من Order Block."""
from dataclasses import dataclass

import pandas as pd

SWING = 2            # عدد الشموع على كل جهة لتأكيد القمة/القاع
SWEEP_WINDOW = 20    # أقصى عدد شموع M15 بين السحب والكسر
RR = 2.0             # الهدف = ضعفي المخاطرة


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


def find_signal(symbol, h4, m15):
    """إشارة إذا كانت آخر شمعة M15 مغلقة هي شمعة CHoCH مكتملة الشروط، وإلا None."""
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

    # Order Block: آخر شمعة معاكسة قبل الاندفاع
    ob = next((i for i in range(last - 1, sweep - 1, -1) if (o[i] - c[i]) * side > 0), sweep)
    entry = float(h[ob] if side == 1 else l[ob])
    sl = float(wick[sweep])
    risk = (entry - sl) * side
    if risk <= 0 or (c[last] - entry) * side < 0:
        return None
    sl -= side * risk * 0.1                # هامش صغير للسبريد
    risk = (entry - sl) * side
    return Signal(symbol, "buy" if side == 1 else "sell", entry, sl,
                  entry + side * RR * risk, m15.index[last])
