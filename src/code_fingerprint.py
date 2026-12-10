"""Fingerprint of the app's own code, so the launcher can tell when a running server is outdated.

After `git pull`, an old server started earlier keeps serving the old routes (new API calls get
HTTP 404). The server reports the fingerprint it was started with in /api/health; the launcher
compares it with the files on disk and restarts the server when they differ.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def code_fingerprint(root: Path = ROOT) -> str:
    files = sorted((root / 'src').glob('*.py')) + [root / 'web/index.html', root / 'web/static/app.js']
    h = hashlib.sha1()
    for path in files:
        if path.name.startswith('test_') or not path.exists():
            continue
        h.update(path.name.encode('utf-8'))
        # Normalise line endings so a CRLF checkout and an LF checkout give the same fingerprint.
        h.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]
