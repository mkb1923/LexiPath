"""Prototipi tek çift tıklamayla, görünür komut penceresi açmadan başlatır.

Eğer daha önce başlatılmış eski bir sunucu açık kalmışsa (ör. `git pull` öncesinden), kod parmak izi
farklı olduğu için o sunucu kapatılır ve güncel kodla yeniden başlatılır.
"""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import time
from urllib.request import Request, urlopen
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parent))
from code_fingerprint import code_fingerprint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PORT = 8765
URL = f'http://127.0.0.1:{PORT}'


def health():
    try:
        with urlopen(URL + '/api/health', timeout=0.6) as response:
            return json.load(response)
    except Exception:
        return None


def ready(expected_fingerprint=None):
    data = health()
    if not data:
        return False
    ok = (
        data.get('status') == 'ready'
        and data.get('language_pair') == 'en_to_es'
        and int(data.get('kademe', 0)) >= 1
        and int(data.get('raw_features', 0)) >= 12
    )
    if ok and expected_fingerprint is not None:
        ok = data.get('code_fingerprint') == expected_fingerprint
    return ok


def _kill_port_owner_windows():
    """Last resort for servers too old to have /api/admin/shutdown: end the process listening on PORT."""
    try:
        out = subprocess.run(['netstat', '-ano', '-p', 'TCP'], capture_output=True, text=True, timeout=5,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout
    except Exception:
        return
    for line in out.splitlines():
        m = re.search(rf'127\.0\.0\.1:{PORT}\s+\S+\s+LISTENING\s+(\d+)', line)
        if m:
            subprocess.run(['taskkill', '/PID', m.group(1), '/F'], capture_output=True, timeout=5,
                           creationflags=subprocess.CREATE_NO_WINDOW)


def stop_outdated_server():
    try:
        req = Request(URL + '/api/admin/shutdown', data=b'{}', method='POST',
                      headers={'Content-Type': 'application/json', 'X-LexiPath-Launcher': '1'})
        urlopen(req, timeout=2).read()
    except Exception:
        pass
    for _ in range(20):
        if health() is None:
            return
        time.sleep(0.25)
    if os.name == 'nt':
        _kill_port_owner_windows()
        for _ in range(20):
            if health() is None:
                return
            time.sleep(0.25)


def main():
    expected = code_fingerprint()
    if health() is not None and not ready(expected):
        stop_outdated_server()
    if not ready(expected):
        log_path = ROOT / 'tmp/lexipath_server.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', encoding='utf-8') as log:
            subprocess.Popen([str(ROOT / '.venv/Scripts/python.exe'), str(ROOT / 'src/app_server.py'), '--port', str(PORT)],
                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        for _ in range(60):
            if ready(expected):
                break
            time.sleep(0.25)
        else:
            if os.name == 'nt':
                import ctypes
                ctypes.windll.user32.MessageBoxW(0, 'Uygulama başlatılamadı. tmp/lexipath_server.log dosyasını kontrol edin.', 'LexiPath', 0)
            return
    if '--no-browser' not in sys.argv:
        webbrowser.open(URL)


if __name__ == '__main__':
    main()
