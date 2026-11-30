"""Gửi cảnh báo mua/bán trong docs/data/latest.json lên điện thoại.

Kênh (bật kênh nào có cấu hình):
- ntfy:     biến NTFY_TOPIC (mặc định đặt trong workflow). Cài app ntfy, bấm + và nhập đúng tên topic.
- Telegram: secrets TELEGRAM_BOT_TOKEN và TELEGRAM_CHAT_ID.
Mỗi bản (phiên + giữa phiên/chốt) chỉ gửi một lần, nhớ trong docs/data/notified.json.
"""
import json
import os
import sys

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'docs', 'data')
SITE = 'https://kevintran07129x-cell.github.io/tin-hieu-ta/'


def vnd(d):
    return f'{d[8:10]}/{d[5:7]}'


def message(L):
    m = L['market']; intr = m.get('intraday')
    head = (f"Giữa phiên {vnd(m['session'])} lúc {L['generated'][11:]} (tạm tính, chưa chốt)" if intr
            else f"Chốt phiên {vnd(m['session'])}")
    lines = [f"{head} · VN-Index {m['vnindex']} ({m['chg']:+.2f}%) · {m['regime']}"]
    al = L.get('alerts') or []
    sells = [a for a in al if a['k'] == 'sell']; buys = [a for a in al if a['k'] == 'buy']
    if sells:
        lines.append('BÁN:')
        lines += [f"• {a['s']} {a['px']} [{a['set']}] {a['note']}" for a in sells]
    if buys:
        lines.append('MUA:' + (' (nếu đóng cửa giữ nguyên, mua mở cửa phiên sau)' if intr else ' (mua mở cửa phiên sau)'))
        lines += [f"• {a['s']} {a['px']} [{a['set']}] {a['note']}" for a in buys]
    if not al:
        lines.append('Không có tín hiệu mua/bán mới.')
    lines.append(SITE)
    title = f"{'Giữa phiên' if intr else 'Chốt phiên'}: {len(buys)} mua, {len(sells)} bán"
    return title, '\n'.join(lines)


def main():
    L = json.load(open(os.path.join(D, 'latest.json'), encoding='utf-8'))
    key = f"{L['market']['session']}-{'trua' if L['market'].get('intraday') else 'chot'}"
    np_ = os.path.join(D, 'notified.json')
    sent = json.load(open(np_)) if os.path.exists(np_) else {}
    if sent.get('last') == key and os.environ.get('FORCE_NOTIFY') != '1':
        print('Đã gửi bản', key, ', bỏ qua'); return
    title, body = message(L)
    print(title); print(body)
    ok = False
    topic = os.environ.get('NTFY_TOPIC')
    if topic:
        try:
            r = requests.post(f'https://ntfy.sh/{topic}', data=body.encode('utf-8'), timeout=20,
                              headers={'Title': title.encode('utf-8'), 'Tags': 'chart_with_upwards_trend', 'Click': SITE,
                                       'Priority': 'high' if (L.get('alerts')) else 'default'})
            print('ntfy', r.status_code); ok |= r.ok
        except Exception as e:  # noqa: BLE001
            print('ntfy lỗi', e)
    tok, chat = os.environ.get('TELEGRAM_BOT_TOKEN'), os.environ.get('TELEGRAM_CHAT_ID')
    if tok and chat:
        try:
            r = requests.post(f'https://api.telegram.org/bot{tok}/sendMessage', timeout=20,
                              json=dict(chat_id=chat, text=f'{title}\n{body}', disable_web_page_preview=True))
            print('telegram', r.status_code); ok |= r.ok
        except Exception as e:  # noqa: BLE001
            print('telegram lỗi', e)
    if ok:
        json.dump(dict(last=key), open(np_, 'w'))
    elif not topic and not (tok and chat):
        print('Chưa cấu hình kênh gửi.')


if __name__ == '__main__':
    sys.exit(main())
