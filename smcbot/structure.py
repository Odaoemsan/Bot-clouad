"""أدوات مشتركة: القمم والقيعان وكسر الهيكل."""
from dataclasses import dataclass

import pandas as pd

SWING = 2            # عدد الشموع على كل جهة لتأكيد القمة/القاع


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
