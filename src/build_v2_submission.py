"""V2 submission packager producing LexiPath_v2_Final.zip without touching legacy LexiPath_Midterm.zip."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'output/submission'
ARCHIVE_NAME = 'LexiPath_v2_Final.zip'
EXCLUDED_V2_MODEL_FILES = {'supervised_7_benchmark_models.joblib'}


def collect_v2_files() -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []

    def add_tree(rel_dir: str, ignore_names: set[str] | None = None, ignore_prefixes: tuple[str, ...] = ()):
        base = ROOT / rel_dir
        if not base.exists():
            return
        for path in sorted(base.rglob('*')):
            if not path.is_file():
                continue
            # downloaded model caches are fetched by Kurulum.cmd (setup_v2_offline.py --download-if-missing)
            if '__pycache__' in path.parts or 'whisper_cache' in path.parts or 'text_embed_minilm' in path.parts:
                continue
            if path.suffix in {'.sqlite3', '.db', '.log', '.pyc'}:
                continue
            if ignore_names and path.name in ignore_names:
                continue
            rel = path.relative_to(ROOT).as_posix()
            if ignore_prefixes and any(rel.startswith(p) for p in ignore_prefixes):
                continue
            entries.append((path, rel))

    add_tree('src')
    add_tree('web')
    add_tree('data/v2')
    add_tree('data/prepared/slam_es_en_500', ignore_names={'test_exercises.jsonl'})
    add_tree('outputs/v2_models', ignore_names=EXCLUDED_V2_MODEL_FILES)
    add_tree('outputs/v2_diagrams')
    add_tree('LICENSES')

    for single in [
        'docs/requirements_v2.md',
        'docs/kademe_1_final_report.md',
        'docs/kademe_2_report.md',
        'requirements-v2.txt',
        'Baslat.cmd',
        'Kurulum.cmd',
        'README.md',
    ]:
        p = ROOT / single
        if p.exists() and p.is_file():
            entries.append((p, single))

    return entries


def build_v2_submission(dry_run: bool = False) -> dict:
    entries = collect_v2_files()
    rel_paths = [rel for _, rel in entries]
    assert 'data/v2/catalog_es_en_100.json' in rel_paths
    assert 'outputs/v2_models/supervised_v2.joblib' in rel_paths
    assert 'requirements-v2.txt' in rel_paths
    assert not any(p.endswith(('.sqlite3', '.db', '.log', '.pyc')) for p in rel_paths)

    manifest = [
        {
            'path': rel,
            'bytes': src.stat().st_size,
            'sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
        }
        for src, rel in entries
    ]

    if dry_run:
        return {
            'dry_run': True,
            'archive': str(OUT_DIR / ARCHIVE_NAME),
            'files': len(manifest),
            'total_bytes': sum(m['bytes'] for m in manifest),
            'manifest_sample': [m['path'] for m in manifest[:15]],
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_root = Path(tempfile.mkdtemp(prefix='_build_v2_', dir=OUT_DIR)).resolve()
    try:
        stage = build_root / 'LexiPath_v2'
        stage.mkdir()
        for src, rel in entries:
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        (stage / 'MANIFEST_V2.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        archive_path = OUT_DIR / ARCHIVE_NAME
        with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=7) as zf:
            zf.writestr('LexiPath_v2/tmp/', '')
            for src_file in sorted(stage.rglob('*')):
                if src_file.is_file():
                    zf.write(src_file, 'LexiPath_v2/' + src_file.relative_to(stage).as_posix())
        return {
            'dry_run': False,
            'archive': str(archive_path),
            'files': len(manifest) + 1,
            'bytes': archive_path.stat().st_size,
            'sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        }
    finally:
        shutil.rmtree(build_root, ignore_errors=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(build_v2_submission(dry_run=args.dry_run), indent=2))
