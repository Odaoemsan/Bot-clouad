"""ICT 2022 على M5: اتجاه H1+H4 ثم Sweep ← CISD ← MSS ← FVG، والدخول من أول حافة."""
from dataclasses import dataclass

import pandas as pd

from .structure import SWING, Signal, structure, swings

SWEEP_WINDOW = 24     # ساعتان على M5
EXPIRY = 12           # ساعة لتفعيل الأمر
MIN_RR = 2.0


@dataclass
class Setup(Signal):
    sweep_time: pd.Timestamp = None

    @property
    def rr(self):
        return abs(self.tp - self.entry) / abs(self.entry - self.sl)


def in_session(t):
    """لندن 2-5 ونيويورك 7-10 بتوقيت نيويورك."""
    h = t.tz_convert("America/New_York").hour
    return 2 <= h < 5 or 7 <= h < 10


def liquidity(h1, m5, side):
    """أهداف لم تُؤخذ بعد: قمم/قيعان H1 وقمة/قاع اليوم السابق."""
    col, pick = ("High", 0) if side == 1 else ("Low", 1)
    best = max if side == 1 else min
    out = []
    for i in swings(h1)[pick]:
        level = h1[col].iloc[i]
        later = pd.concat([h1[col].iloc[i + 1:], m5[col][m5.index > h1.index[i] + pd.Timedelta(hours=1)]])
        if later.empty or (best(later) - level) * side < 0:
            out.append(float(level))
    today = m5.index[-1].normalize()
    before = m5[m5.index < today]
    if not before.empty:
        day = before[before.index >= before.index[-1].normalize()]
        level = float(best(day[col]))
        if (best(m5[col][m5.index >= today]) - level) * side < 0:
            out.append(level)
    return out


def bias(h1, h4):
    a, b = structure(h1.iloc[-200:]), structure(h4.iloc[-200:])
    return a[-1].side if a and b and a[-1].side == b[-1].side else 0


def find_setup(symbol, h1, h4, m5, strict=True, sessions=False):
    """إعداد إذا كانت آخر شمعة M5 مغلقة قد أكملت FVG وكل الشروط، وإلا None."""
    if sessions and not in_session(m5.index[-1] + pd.Timedelta(minutes=5)):
        return None
    o, h, l, c = (m5[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    last = len(m5) - 1
    # FVG أولاً لأنها أرخص فحص
    up, down = l[last] > h[last - 2], h[last] < l[last - 2]
    if not (up or down):
        return None
    side = bias(h1, h4)
    if not ((side == 1 and up) or (side == -1 and down)):
        return None

    if not strict:
        # إزاحة: جسم الشمعة الوسطى أكبر من كل جسم من الخمسة قبلها
        body = abs(c - o)
        if body[last - 1] <= body[last - 6:last - 1].max() or (c[last - 1] - o[last - 1]) * side <= 0:
            return None

    wick, against = (l, h) if side == 1 else (h, l)
    highs, lows = swings(m5)
    pivots, opposite = (lows, highs) if side == 1 else (highs, lows)

    sweep = None
    for i in range(last - 2, max(last - SWEEP_WINDOW, 2), -1):
        prior = [p for p in pivots if p + SWING < i]
        if prior and (wick[prior[-1]] - wick[i]) * side > 0 and (c[i] - wick[prior[-1]]) * side > 0:
            sweep = i
            break
    if sweep is None or any((wick[sweep] - wick[i]) * side > 0 for i in range(sweep + 1, last + 1)):
        return None
    after = c[sweep + 1:last + 1]

    # CISD: إغلاق يتجاوز فتح سلسلة الشموع التي صنعت السحب
    j = sweep
    while j > 0 and (o[j] - c[j]) * side <= 0 and sweep - j < 3:
        j -= 1
    while j > 0 and (o[j - 1] - c[j - 1]) * side > 0:
        j -= 1
    if strict and not ((after - o[j]) * side > 0).any():
        return None
    # MSS: إغلاق يكسر آخر قمة/قاع معاكس قبل السحب
    prior = [p for p in opposite if p < sweep]
    if not prior or not ((after - against[prior[-1]]) * side > 0).any():
        return None

    entry = float(l[last] if side == 1 else h[last])
    sl = float(wick[sweep])
    sl -= (entry - sl) * 0.1
    risk = (entry - sl) * side
    if risk <= 0:
        return None
    targets = [x for x in liquidity(h1, m5, side) if (x - entry) * side > 0]
    if not targets:
        return None
    tp = min(targets) if side == 1 else max(targets)
    if strict and (tp - entry) * side < MIN_RR * risk:
        return None
    return Setup(symbol, "buy" if side == 1 else "sell", entry, sl, tp,
                 m5.index[last], m5.index[sweep])
