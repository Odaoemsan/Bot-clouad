"""تشغيلة واحدة: يفحص كل الأزواج ويرسل الإشارات الجديدة إلى تلغرام ثم يخرج."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests

from .data import SYMBOLS, load, to_h4
from .strategy import find_signal

STATE = Path("state/sent.json")


def send(text):
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage",
            data={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": text}, timeout=20)
    except requests.RequestException as e:
        # لا نطبع الرابط لأنه يحوي التوكن والسجلات عامة
        raise RuntimeError(f"تعذر الاتصال بتلغرام: {type(e).__name__}") from None
    if not r.ok:
        raise RuntimeError(f"تلغرام رفض الرسالة: {r.status_code}")


def message(s):
    d = 3 if "JPY" in s.symbol else 2 if s.symbol == "GOLD" else 5
    arrow = "🟢 شراء" if s.side == "buy" else "🔴 بيع"
    return (f"{arrow} {s.symbol}\n"
            f"أمر معلق (Limit): {s.entry:.{d}f}\n"
            f"وقف الخسارة: {s.sl:.{d}f}\n"
            f"الهدف: {s.tp:.{d}f}\n"
            f"شمعة الإشارة: {s.time:%Y-%m-%d %H:%M} UTC\n"
            "⚠️ استراتيجية تجريبية، ليست نصيحة مالية.")


def main():
    if "--test" in sys.argv:
        send("✅ البوت متصل")
        return
    sent = json.loads(STATE.read_text()) if STATE.exists() else []
    now = pd.Timestamp.now(tz="UTC")
    failed = 0
    for symbol, ticker in SYMBOLS.items():
        try:
            h1, m15 = load(ticker)
            h4 = to_h4(h1)
            # آخر شمعتين حتى لا تضيع إشارة إذا تأخر التشغيل
            for cut in (1, 0):
                part = m15.iloc[:len(m15) - cut]
                if part.empty or now - part.index[-1] > pd.Timedelta(minutes=50):
                    continue
                end = part.index[-1] + pd.Timedelta(minutes=15)
                s = find_signal(symbol, h4[h4.index + pd.Timedelta(hours=4) <= end], part)
                if s and s.key not in sent:
                    send(message(s))
                    sent.append(s.key)
        except Exception as e:
            failed += 1
            print(f"{symbol}: {type(e).__name__}: {e}")
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(sent[-500:]))
    print(f"تم الفحص، أخطاء: {failed}/{len(SYMBOLS)}")
    if failed == len(SYMBOLS):
        sys.exit(1)


if __name__ == "__main__":
    main()
