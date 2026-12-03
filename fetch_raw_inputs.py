"""download the raw inputs of §1a from their Zenodo record into database/ and check them.

    python fetch_raw_inputs.py [DEST]

DEST defaults to $CADENCE_DB_DIR, else database/ next to this file. A file already in DEST
with the pinned SHA-256 is kept; any other copy is replaced. Exit 1 when a download does
not match its pinned size or SHA-256. Only §1a (parse, merge, quality gates) reads these
files; the release ships its output, data/01_gated_*.parquet, so the other stages need
neither. To rerun §1a, fetch the files, then delete data/01_gated_meta.parquet.
"""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

RECORD = '24736011'   # Zenodo record of the raw inputs
DOI    = '10.5281/zenodo.24736011'
URL    = 'https://zenodo.org/records/{record}/files/{name}?download=1'
# name: (size in bytes, SHA-256)
FILES  = {'ALCDEF_ALL.zip': (135_505_325, 'e006ee9f8a32c7970c50884bb1464b12d3877ec34c9edf9b9ffdebe3adb7da8b'),
          'lc_summary.csv': (6_238_907, 'b5fb23ed3ee92a6bc6652dfc766ac628f785ecf7ca29ad1071180d399ae5ce91')}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(dest, record=RECORD, files=None, url=URL):
    """download each file in `files` ({name: (size, sha256)}) into dest; returns the names that failed."""
    files = FILES if files is None else files
    dest  = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    bad = []
    for name, (size, digest) in files.items():
        out = dest / name
        if out.exists() and out.stat().st_size == size and sha256(out) == digest:
            print(f'{name}: present, checksum ok')
            continue
        part = out.with_name(out.name + '.part')
        print(f'{name}: downloading {size / 1e6:.1f} MB from record {record}')
        with urllib.request.urlopen(url.format(record=record, name=name)) as r, open(part, 'wb') as f:
            for block in iter(lambda: r.read(1 << 20), b''):
                f.write(block)
        got = (part.stat().st_size, sha256(part))
        if got != (size, digest):
            print(f'{name}: size {got[0]}, sha256 {got[1]}; expected size {size}, sha256 {digest}; kept as {part.name}')
            bad.append(name)
            continue
        part.replace(out)
        print(f'{name}: saved, checksum ok')
    return bad


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dest = argv[0] if argv else os.environ.get('CADENCE_DB_DIR') or Path(__file__).resolve().parent / 'database'
    print(f'raw inputs: doi:{DOI} -> {dest}')
    return 1 if fetch(dest) else 0


if __name__ == '__main__':
    sys.exit(main())
