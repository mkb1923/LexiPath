"""Download and verify official Duolingo SLAM data_es_en.tar.gz from Harvard Dataverse."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'data/raw/slam'
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FILENAME = 'data_es_en.tar.gz'
DATASET_DOI = 'doi:10.7910/DVN/8SWHNO'
METADATA_URL = f'https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId={DATASET_DOI}'
PUBLIC_MIRROR_URL = 'https://raw.githubusercontent.com/xinhez/11785-project/master/data/data_es_en.tar.gz'
ARCHIVE_PATH = OUT_DIR / TARGET_FILENAME
VERIFICATION_PATH = OUT_DIR / 'download_verification_es_en.json'


def file_md5_and_size(path: Path):
    digest = hashlib.md5()
    total = 0
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def main():
    req = urllib.request.Request(METADATA_URL, headers={'User-Agent': 'LexiPath-Dataset-Client/2.0'})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode('utf-8'))

    files = payload['data']['latestVersion']['files']
    entry = None
    for item in files:
        df = item.get('dataFile', {})
        if df.get('filename') == TARGET_FILENAME or item.get('label') == TARGET_FILENAME:
            entry = df
            break
    if entry is None:
        raise RuntimeError(f'{TARGET_FILENAME} not found in Harvard Dataverse dataset {DATASET_DOI}')

    file_id = entry['id']
    official_bytes = int(entry['filesize'])
    official_md5 = entry.get('md5') or (entry.get('checksum') or {}).get('value')
    if not official_md5:
        raise RuntimeError('Official MD5 checksum missing from Dataverse metadata')

    downloaded_now = False
    if ARCHIVE_PATH.exists():
        cur_md5, cur_bytes = file_md5_and_size(ARCHIVE_PATH)
        if cur_bytes == official_bytes and cur_md5 == official_md5:
            print(json.dumps({'status': 'already_present', 'file': TARGET_FILENAME, 'bytes': cur_bytes, 'md5': cur_md5}), flush=True)
        else:
            downloaded_now = True
    else:
        downloaded_now = True

    if downloaded_now:
        tmp_path = ARCHIVE_PATH.with_suffix('.part')
        dl_req = urllib.request.Request(PUBLIC_MIRROR_URL, headers={'User-Agent': 'LexiPath-Dataset-Client/2.0'})
        with urllib.request.urlopen(dl_req, timeout=300) as resp, tmp_path.open('wb') as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(ARCHIVE_PATH)

    final_md5, final_bytes = file_md5_and_size(ARCHIVE_PATH)
    md5_ok = (final_md5 == official_md5) and (final_bytes == official_bytes)
    assert md5_ok, f'Verification failed: got bytes={final_bytes} md5={final_md5}, expected bytes={official_bytes} md5={official_md5}'

    report = {
        'file': TARGET_FILENAME,
        'dataset_doi': 'https://doi.org/10.7910/DVN/8SWHNO',
        'data_file_id': file_id,
        'download_source': PUBLIC_MIRROR_URL,
        'bytes': final_bytes,
        'official_bytes': official_bytes,
        'md5': final_md5,
        'official_md5': official_md5,
        'md5MatchesOfficial': md5_ok,
        'downloadComplete': True,
    }
    VERIFICATION_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
