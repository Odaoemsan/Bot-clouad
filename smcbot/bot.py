"""تشغيلة واحدة: يفحص الأزواج (النمط د على M15)، يرسل التوصيات، ويرد على /start ثم يخرج."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests

from .backtest_m5 import outcome
from .data import SYMBOLS, to_h4
from .smc_mtf import EXPIRY, find_setup, load
from .structure import structure

STATE = Path("state/bot.json")
TZ = "Asia/Damascus"
FINAL = ("ربحت", "خسرت", "ألغيت")


def api(method, **data):
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/{method}",
            data=data, timeout=20)
    except requests.RequestException as e:
        # لا نطبع الرابط لأنه يحوي التوكن والسجلات عامة
        raise RuntimeError(f"تعذر الاتصال بتلغرام: {type(e).__name__}") from None
    if not r.ok:
        raise RuntimeError(f"تلغرام رفض الطلب {method}: {r.status_code}")
    return r.json()["result"]


def send(text):
    api("sendMessage", chat_id=os.environ["TELEGRAM_CHAT_ID"], text=text, parse_mode="HTML")


def digits(symbol):
    return 3 if "JPY" in symbol else 2 if symbol == "GOLD" else 5


def fmt(symbol, x):
    return f"{x:.{digits(symbol)}f}"


def pip_size(symbol):
    return 0.1 if symbol == "GOLD" else 0.01 if "JPY" in symbol else 0.0001


def pips(symbol, a, b):
    return abs(a - b) / pip_size(symbol)


def hhmm(t):
    return pd.Timestamp(t).tz_convert(TZ).strftime("%H:%M")


def sign(x):
    return f"{x:+.1f}"


def reason(side):
    if side == "buy":
        return ("كسر هيكل صاعد على H4، ثم سحب سيولة تحت قاع سابق على M15 "
                "وCHoCH صاعد، والدخول عند أول منطقة OB أو FVG.")
    return ("كسر هيكل هابط على H4، ثم سحب سيولة فوق قمة سابقة على M15 "
            "وCHoCH هابط، والدخول عند أول منطقة OB أو FVG.")


def message(s):
    side = "شراء" if s.side == "buy" else "بيع"
    icon = "🟢" if s.side == "buy" else "🔴"
    valid = s.time + pd.Timedelta(minutes=15 * (EXPIRY + 1))
    risk = pips(s.symbol, s.entry, s.sl)
    reward = pips(s.symbol, s.entry, s.tp)
    return (
        f"{icon} <b>توصية {side} {s.symbol}</b> · النمط د\n"
        f"━━━━━━━━━━━━\n"
        f"🕒 وقت التوصية: {hhmm(s.time)} (دمشق)\n"
        f"🎯 الدخول (Limit): <b>{fmt(s.symbol, s.entry)}</b>\n"
        f"🛑 وقف الخسارة: {fmt(s.symbol, s.sl)}  (−{risk:.0f} نقطة)\n"
        f"✅ الهدف: {fmt(s.symbol, s.tp)}  (+{reward:.0f} نقطة · {s.rr:.1f}R)\n"
        f"━━━━━━━━━━━━\n"
        f"📌 السبب: {reason(s.side)}\n"
        f"⏳ صالحة حتى {hhmm(valid)} (دمشق) إن لم يتفعّل الأمر.\n"
        f"⚠️ استراتيجية تجريبية، ولا تضمن الربح."
    )


STOP_PIPS = 20   # وقف الخسارة
TP_PIPS = 20     # الهدف الأول


def stop_size(symbol):
    return STOP_PIPS * pip_size(symbol)


def find_new(symbol, h4, m15, used):
    """إعدادات من آخر الشموع لم تُرسل ولم يلمس السعر دخولها أو هدفها (لا دخول متأخر)."""
    for end in range(max(len(m15) - 4, 100), len(m15)):
        part = m15.iloc[max(0, end - 399):end + 1]
        t = part.index[-1] + pd.Timedelta(minutes=15)
        bias = structure(h4[h4.index + pd.Timedelta(hours=4) <= t].iloc[-200:])
        if not bias:
            continue
        s = find_setup(symbol, bias[-1].side, [], None, part, need_zone=False, stop=stop_size(symbol))
        if not s:
            continue
        side = 1 if s.side == "buy" else -1
        s.tp = s.entry + side * TP_PIPS * pip_size(symbol)   # الهدف 20 pip
        key = f"{symbol}|{s.sweep_time.isoformat()}"
        later = m15.iloc[end + 1:]
        side = 1 if s.side == "buy" else -1
        touched = any((s.entry - (lo if side == 1 else hi)) * side >= 0
                      or ((hi if side == 1 else lo) - s.tp) * side >= 0
                      for hi, lo in zip(later["High"], later["Low"]))
        if key not in used and not touched:
            yield key, s


def line_of(x):
    """سطر لكل توصية: الحالة والنتيجة بالـR."""
    st = x.get("status", "بانتظار الدخول")
    side = "شراء" if x["side"] == "buy" else "بيع"
    head = f"• {x['symbol']} {side} {fmt(x['symbol'], x['entry'])} ({hhmm(x['time'])})"
    if st == "ربحت":
        return f"{head} — ✅ ربحت {sign(x.get('r', 0))}R"
    if st == "خسرت":
        return f"{head} — ❌ خسرت −1.0R"
    if st == "مفعّلة":
        return f"{head} — ⏳ مفعّلة، عائم {sign(x.get('ur', 0))}R"
    if st == "ألغيت":
        return f"{head} — ⚪ ملغاة (لم تُفعّل)"
    return f"{head} — بانتظار الدخول"


def status(state, now):
    signals = state.get("signals", [])
    won = [x for x in signals if x.get("status") == "ربحت"]
    lost = [x for x in signals if x.get("status") == "خسرت"]
    open_ = [x for x in signals if x.get("status") == "مفعّلة"]
    cancelled = [x for x in signals if x.get("status") == "ألغيت"]
    net = sum(x.get("r", 0) for x in won) - len(lost)
    floating = sum(x.get("ur", 0) for x in open_)

    lines = ["📊 <b>تقرير النمط د</b>", "━━━━━━━━━━━━",
             f"إجمالي التوصيات: {len(signals)} (آخر 100)",
             f"✅ رابحة: {len(won)}   ❌ خاسرة: {len(lost)}   "
             f"⏳ مفعّلة: {len(open_)}   ⚪ ملغاة: {len(cancelled)}",
             f"صافي المحسوم: <b>{sign(net)}R</b>",
             f"العائم على المفعّلة: {sign(floating)}R"]

    scan = state.get("last_scan")
    if scan:
        lines.append(f"آخر فحص: {pd.Timestamp(scan).tz_convert(TZ):%m-%d %H:%M} (دمشق)، "
                     f"أخطاء {state.get('errors', 0)}/{len(SYMBOLS)}")

    if open_:
        lines += ["━━━━━━━━━━━━", "<b>الصفقات المفعّلة:</b>"]
        lines += [line_of(x) for x in open_[-10:]]

    recent = [x for x in signals if now - pd.Timestamp(x["time"]) < pd.Timedelta(hours=24)]
    lines += ["━━━━━━━━━━━━", "<b>توصيات آخر 24 ساعة:</b>"]
    lines += [line_of(x) for x in recent[-10:]] or ["لا توصيات خلال آخر 24 ساعة"]
    return "\n".join(lines)


def update_status(signal, m5):
    """حالة الصفقة من أسعار Yahoo (تقديرية): ربح/خسارة/عائم/ملغاة."""
    if signal.get("status") in FINAL:
        return
    future = m5[m5.index > pd.Timestamp(signal["time"])]
    side = 1 if signal["side"] == "buy" else -1
    risk = abs(signal["entry"] - signal["sl"])
    rr = abs(signal["tp"] - signal["entry"]) / risk
    s = type("S", (), dict(signal, rr=rr))
    r = outcome(s, future, EXPIRY)
    if r == "open":
        signal["status"] = "مفعّلة"
        last = float(m5["Close"].iloc[-1])
        signal["ur"] = round((last - signal["entry"]) * side / risk, 2)
    elif r is not None:
        signal["status"] = "ربحت" if r > 0 else "خسرت"
        signal["r"] = round(float(r), 2)
        signal.pop("ur", None)
    else:
        early = future.iloc[:EXPIRY]
        reached = ((early["High"] if side == 1 else early["Low"]) - signal["tp"]) * side >= 0
        if len(future) >= EXPIRY or reached.any():
            signal["status"] = "ألغيت"


def scan(state, now):
    failed = 0
    used = state.setdefault("used", [])
    signals = state.setdefault("signals", [])
    for symbol, ticker in SYMBOLS.items():
        try:
            h1, m15 = load(ticker)
            h4 = to_h4(h1)
            for x in signals:
                if x["symbol"] == symbol:
                    update_status(x, m15)
            if m15.empty or now - m15.index[-1] > pd.Timedelta(minutes=45):
                continue
            for key, s in find_new(symbol, h4, m15, used):
                if key in used:
                    continue
                send(message(s))
                used.append(key)
                signals.append(dict(symbol=symbol, side=s.side, entry=s.entry, sl=s.sl,
                                    tp=s.tp, rr=round(float(s.rr), 2), time=s.time.isoformat()))
        except Exception as e:
            failed += 1
            print(f"{symbol}: {type(e).__name__}: {e}")
    state.update(last_scan=now.isoformat(), errors=failed,
                 used=used[-500:], signals=signals[-100:])
    print(f"تم الفحص، أخطاء: {failed}/{len(SYMBOLS)}")
    return failed


def wants_status(state):
    """هل أرسل صاحب البوت /start أو /status منذ آخر تشغيلة؟ نتجاهل أي شخص آخر."""
    updates = api("getUpdates", offset=state.get("offset", 0), timeout=0)
    asked = False
    for u in updates:
        state["offset"] = u["update_id"] + 1
        m = u.get("message") or {}
        if (str(m.get("chat", {}).get("id")) == os.environ["TELEGRAM_CHAT_ID"]
                and m.get("text", "").startswith(("/start", "/status"))):
            asked = True
    return asked


def save(state):
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state))


def main():
    if "--test" in sys.argv:
        send(f"✅ البوت متصل: النمط د على {len(SYMBOLS)} زوج")
        return
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if state.get("strategy") != "D":     # لا نخلط توصيات الاستراتيجية السابقة
        state = {"strategy": "D", "offset": state.get("offset", 0)}
    now = pd.Timestamp.now(tz="UTC")
    try:
        asked = wants_status(state)
    except RuntimeError as e:
        print(e)
        asked = False
    failed = scan(state, now)
    if asked:
        send(status(state, now))
    save(state)
    if failed == len(SYMBOLS):
        sys.exit(1)


if __name__ == "__main__":
    main()
