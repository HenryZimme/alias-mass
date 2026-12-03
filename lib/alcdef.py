"""Reads ALCDEF light-curve sessions, joins LCDB summary values, merges sessions per asteroid and exports the corpus.

Parsing is parallelised across CPU cores. The notebook calls extract_alcdef_zip,
load_alcdef_directory, load_summary and join_summary, merge_by_asteroid,
apply_selection (the coarse selection), the quality gates (gates.py) and then
export_parquet. merge_by_asteroid keeps calibrated apparent magnitudes only
(DIFFERMAGS=FALSE, REDUCEDMAGS=NONE), then the dominant photometric band and the
dominant observatory site (MPCCODE, else lon/lat), both chosen by 15-min bin count;
it removes duplicate (jd, mag) rows and sorts the asteroids by object_id.
"""

import os
import re
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from multiprocessing import Pool, cpu_count

from console import item, bar, timer


@dataclass
class ALCDEFRecord:
    """one ALCDEF session before merge_by_asteroid, one asteroid after it.

    data has columns jd, mag, magerr; period, period_err, amplitude and quality
    come from the LCDB summary (join_summary).
    """
    # identifiers
    object_number: Optional[str]   = None
    object_name:   Optional[str]   = None
    mpcdesig:      Optional[str]   = None
    lcblockid:     Optional[str]   = None
    sessiondate:   Optional[str]   = None

    # from lcdb summary join
    period:        Optional[float] = None   # hours
    period_err:    Optional[float] = None   # hours
    amplitude:     Optional[float] = None   # mag
    quality:       Optional[str]   = None   # LCDB U code, e.g. "3", "3-"

    # viewing geometry and absolute magnitude
    phase_angle:   Optional[float] = None   # degrees
    h_mag:         Optional[float] = None   # mag
    pabl:          Optional[float] = None   # deg, phase-angle bisector longitude
    pabb:          Optional[float] = None   # deg, phase-angle bisector latitude

    # magnitude system flags
    differmags:    Optional[bool]  = None
    reducedmags:   Optional[str]   = None
    magband:       Optional[str]   = None

    # observatory
    mpccode:       Optional[str]   = None
    obs_lon:       Optional[float] = None
    obs_lat:       Optional[float] = None

    # columns jd, mag, magerr
    data: pd.DataFrame = field(default_factory=pd.DataFrame)

    # every KEY=value line of the block, keys upper-cased
    meta: dict = field(default_factory=dict)

    @property
    def site_key(self) -> str:
        """canonical site id: mpccode if present, else lon/lat rounded to 0.1 deg.

        0.1 deg (about 10 km) puts the sessions of one observatory on one key.
        """
        if self.mpccode and self.mpccode.strip():
            return f'MPC:{self.mpccode.strip()}'
        if self.obs_lon is not None and self.obs_lat is not None:
            return f'LL:{round(self.obs_lon, 1)},{round(self.obs_lat, 1)}'
        return 'SITE:UNKNOWN'

    @property
    def is_calibrated(self) -> bool:
        """true only for calibrated apparent magnitudes (not differential, not phase-reduced)."""
        if self.differmags is None or self.reducedmags is None:
            return False
        return (self.differmags is False) and (
            self.reducedmags.strip().upper() == 'NONE'
        )

    @property
    def n_points(self) -> int:
        """number of photometric points in data."""
        return len(self.data)

    @property
    def object_id(self) -> str:
        """asteroid key used by every split and seed: the number with leading zeros
        stripped, else the name, else the MPC designation, else the block id."""
        num = (self.object_number or '').strip().lstrip('0')
        if num:
            return num
        return (self.object_name or self.mpcdesig
                or self.lcblockid or 'UNKNOWN')

    def passes_selection(
        self,
        p_min: Optional[float] = None,          # h; default cfg.p_min_hr
        p_max: Optional[float] = None,          # h; default cfg.p_max_hr
        min_points: Optional[int] = None,       # default cfg.min_points
        min_amplitude: Optional[float] = None,  # mag; default cfg.min_amplitude
        required_quality: Optional[str] = None, # default cfg.required_quality
    ) -> tuple[bool, list[str]]:
        """(ok, reasons): whether the record passes the coarse selection, and one message
        per failed test.

        required_quality 'secure' accepts the LCDB U codes 3 and 3-; any other value
        must match the code exactly; an empty value skips the test.
        """
        from config import cfg
        p_min            = cfg.p_min_hr if p_min is None else p_min
        p_max            = cfg.p_max_hr if p_max is None else p_max
        min_points       = cfg.min_points if min_points is None else min_points
        min_amplitude    = cfg.min_amplitude if min_amplitude is None else min_amplitude
        required_quality = cfg.required_quality if required_quality is None else required_quality
        reasons = []
        if self.period is None:
            reasons.append('period missing')
        elif not (p_min <= self.period <= p_max):
            reasons.append(f'period {self.period:.2f} hr outside [{p_min}, {p_max}]')
        if self.n_points < min_points:
            reasons.append(f'n_points {self.n_points} < {min_points}')
        if self.amplitude is None:
            reasons.append('amplitude missing')
        elif self.amplitude < min_amplitude:
            reasons.append(f'amplitude {self.amplitude:.3f} < {min_amplitude}')
        if required_quality:
            secure_codes = {'3', '3-'}   # LCDB U codes counted as secure
            q = (self.quality or '').strip()
            if required_quality.lower() == 'secure':
                if q not in secure_codes:
                    reasons.append(f"U='{q}' not in {secure_codes}")
            else:
                if q != required_quality:
                    reasons.append(f"quality '{q}' != '{required_quality}'")
        return (len(reasons) == 0), reasons


def _bin15_count(jd_arr: np.ndarray) -> int:
    """number of distinct 15-min time bins occupied by jd_arr (days).

    The bin index is floor(jd * 96); one unit is one 15-min slot. Used to rank bands
    and sites: more occupied bins means better time coverage.
    """
    if len(jd_arr) == 0:
        return 0
    return int(np.unique(np.floor(jd_arr * 24.0 * 4.0)).size)


_FLOAT_FIELDS = {'PHASE', 'HMAG', 'PABL', 'PABB'}
_FILE_NUM_RE  = re.compile(r'ALCDEF_(\d+)_', re.IGNORECASE)   # export files are named ALCDEF_<number>_...


def _file_num(filepath: str) -> Optional[int]:
    m = _FILE_NUM_RE.search(Path(filepath).name)
    return int(m.group(1)) if m else None


def _parse_block(lines: list[str]) -> ALCDEFRecord:
    """parse one metadata+data block into an ALCDEFRecord."""
    rec       = ALCDEFRecord()
    data_rows = []

    for raw in lines:
        line = raw.strip()
        if not line or line.upper() in ('STARTMETADATA', 'ENDMETADATA'):
            continue

        if line.upper().startswith('DATA='):
            val   = line[5:]
            # ALCDEF separates the fields with '|'; ',' is accepted too. Rows that do
            # not parse as numbers are skipped without a count.
            parts = val.replace('|', ',').split(',')
            if len(parts) >= 2:
                try:
                    jd  = float(parts[0].strip())
                    mag = float(parts[1].strip())
                    err = float(parts[2].strip()) if len(parts) > 2 else np.nan
                    data_rows.append((jd, mag, err))
                except ValueError:
                    pass
            continue

        if '=' in line:
            key, _, val   = line.partition('=')
            key           = key.strip().upper()
            val           = val.strip()
            rec.meta[key] = val

            fval = None
            if key in _FLOAT_FIELDS:
                try:
                    fval = float(val)
                except ValueError:
                    pass

            if   key == 'OBJECTNUMBER': rec.object_number = val
            elif key == 'OBJECTNAME':   rec.object_name   = val
            elif key == 'MPCDESIG':     rec.mpcdesig      = val.strip()
            elif key == 'LCBLOCKID':    rec.lcblockid     = val
            elif key == 'SESSIONDATE':  rec.sessiondate   = val
            elif key == 'PHASE':        rec.phase_angle   = fval
            elif key == 'HMAG':         rec.h_mag         = fval
            elif key == 'PABL':         rec.pabl          = fval
            elif key == 'PABB':         rec.pabb          = fval
            elif key == 'DIFFERMAGS':   rec.differmags    = val.strip().upper() == 'TRUE'
            elif key == 'REDUCEDMAGS':  rec.reducedmags   = val.strip()
            elif key == 'MAGBAND':      rec.magband       = val.strip().upper() or None
            elif key == 'MPCCODE':      rec.mpccode       = val.strip() or None
            elif key == 'OBSLONGITUDE':
                try:    rec.obs_lon = float(val.strip())
                except ValueError: pass
            elif key == 'OBSLATITUDE':
                try:    rec.obs_lat = float(val.strip())
                except ValueError: pass

    if data_rows:
        rec.data = pd.DataFrame(data_rows, columns=['jd', 'mag', 'magerr'])

    return rec


def parse_alcdef_file(
    filepath: str,
    num_min: int = 0,
    num_max: int = 10_000_000,
) -> list[ALCDEFRecord]:
    """parse one ALCDEF .txt file into ALCDEFRecords, filtered by asteroid number range."""
    file_num = _file_num(filepath)
    if file_num is not None and not (num_min <= file_num <= num_max):
        return []

    records          = []
    current_block    = []
    first_block_seen = False

    with open(filepath, 'r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if line.strip().upper() == 'STARTMETADATA':
                # lines before the first STARTMETADATA are not part of a block and are dropped
                if current_block and first_block_seen:
                    rec = _parse_block(current_block)
                    n   = rec.object_number
                    try:
                        if n is not None and not (num_min <= int(n) <= num_max):
                            current_block = [line]
                            continue
                    except ValueError:
                        pass
                    records.append(rec)
                first_block_seen = True
                current_block    = [line]
            else:
                current_block.append(line)

    if current_block:
        rec = _parse_block(current_block)
        n   = rec.object_number
        try:
            if n is None or (num_min <= int(n) <= num_max):
                records.append(rec)
        except ValueError:
            records.append(rec)

    return records


def _parse_file_worker(args: tuple) -> tuple[list[ALCDEFRecord], Optional[str]]:
    # the error goes back to the parent: a forked worker's print can be lost
    filepath, num_min, num_max = args
    try:
        return parse_alcdef_file(filepath, num_min=num_min, num_max=num_max), None
    except Exception as exc:
        return [], f'{filepath}: {type(exc).__name__}: {exc}'


def extract_alcdef_zip(zip_path: str, extract_to: str = None,
                       verbose: bool = True) -> str:
    """extract the ALCDEF export zip into extract_to (default <tempdir>/alcdef_raw) and
    return that directory."""
    # local scratch, not the project folder: unzipping tens of thousands of files onto
    # a network-mounted folder (e.g. Google Drive in Colab) is slow
    import tempfile
    extract_to = extract_to or os.path.join(tempfile.gettempdir(), 'alcdef_raw')
    os.makedirs(extract_to, exist_ok=True)
    clock = timer()
    with zipfile.ZipFile(zip_path, 'r') as zf:
        for m in bar(zf.infolist(), 'extract', unit='file', disable=not verbose):
            zf.extract(m, extract_to)
    files = list(Path(extract_to).rglob('*.txt'))
    if verbose:
        item(f'extract: {len(files):,} .txt files -> {extract_to} ({clock})', progress=True)
    return extract_to


def load_alcdef_directory(
    directory: str,
    glob: str       = '**/*.txt',
    num_min: int    = 0,
    num_max: int    = 10_000_000,
    n_workers: int  = None,
    verbose: bool   = True,
) -> list[ALCDEFRecord]:
    """sessions of every file under directory matching glob (recursive by default).

    Files are parsed in sorted order across n_workers processes (default: all CPU
    cores). num_min/num_max filter by asteroid number at file-name and block level.
    Files that fail to parse are skipped and reported.
    """
    files = sorted(Path(directory).glob(glob))
    if not files:
        raise FileNotFoundError(f'no .txt files in {directory!r}; point cfg.alcdef_zip at the alcdef export')

    def _keep(fp):
        n = _file_num(str(fp))
        return n is None or (num_min <= n <= num_max)

    candidates = [fp for fp in files if _keep(fp)]
    workers    = n_workers or cpu_count()

    clock = timer()
    args  = [(str(fp), num_min, num_max) for fp in candidates]
    all_records: list[ALCDEFRecord] = []
    errors: list[str] = []
    pb = bar(total=len(args), desc='parse', unit='file', disable=not verbose)

    def _take(res):
        recs, err = res
        all_records.extend(recs)
        if err:
            errors.append(err)
        pb.update(1)

    if workers == 1:
        for arg in args:
            _take(_parse_file_worker(arg))
    else:
        import warnings
        with warnings.catch_warnings():
            # Python warns that fork() in a multi-threaded process (threads started by
            # JAX or CuPy) can deadlock (a DeprecationWarning since 3.12); the workers
            # only read and parse text files
            warnings.filterwarnings('ignore', message='.*fork.*')
            with Pool(processes=workers) as pool:
                # imap, not imap_unordered: session order (and so every first-of-ties
                # choice in the merge) must not depend on which worker finishes first
                for res in pool.imap(_parse_file_worker, args, chunksize=64):
                    _take(res)
    pb.close()

    if verbose:
        item(f'parse: {len(all_records):,} sessions from {len(candidates):,} of {len(files):,} files, '
             f'{workers} workers ({clock})', progress=True)
    if errors:
        item(f'warning: {len(errors)} files did not parse; first: {errors[0]}', progress=True)
    return all_records


def load_summary(csv_path: str) -> pd.DataFrame:
    """the LCDB summary table, lc_summary.csv from the V4.0 release (stop time 2021-09-02).

    LCDB releases are published at https://minplanobs.org/mpinfo/datazips/;
    LCLIST_PUB_CURRENT.zip there always holds the latest release, which can differ
    from the one used here. The header row is the first line starting with
    'Number'. Period, AmpMax, PErrMax and U are returned as period, amplitude,
    period_err and quality.
    """
    header_row = None
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        for i, line in enumerate(f):
            if line.startswith('"Number"') or line.startswith('Number'):
                header_row = i
                break
    if header_row is None:
        raise ValueError("header row starting with 'Number' not found; check that cfg.lcdb_csv is the lcdb summary csv")

    df         = pd.read_csv(csv_path, skiprows=header_row, dtype=str)
    df.columns = [c.strip().strip('"').strip() for c in df.columns]
    df         = df[~df['Number'].str.startswith('#', na=False)].copy()
    df         = df.drop_duplicates(subset=['Number', 'Name', 'Desig'])

    for col in ('Period', 'AmpMax', 'PErrMax'):
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col].str.strip().str.strip('"'), errors='coerce')
        df.loc[df[col] < -9, col] = np.nan   # LCDB marks missing values with negative sentinels

    for col in ('Number', 'Name', 'Desig', 'U'):
        if col in df.columns:
            df[col] = df[col].str.strip().str.strip('"').str.strip()

    rename_map = {'Period': 'period', 'AmpMax': 'amplitude', 'U': 'quality'}
    if 'PErrMax' in df.columns:
        rename_map['PErrMax'] = 'period_err'
    df = df.rename(columns=rename_map).drop(columns=['AmpMin'], errors='ignore')

    item(f'lcdb summary: {len(df):,} rows', progress=True)
    return df


def join_summary(
    records: list[ALCDEFRecord],
    summary: pd.DataFrame,
    verbose: bool = True,
) -> list[ALCDEFRecord]:
    """copy period, period_err, amplitude and quality from the LCDB summary onto records.

    Records are matched by asteroid number, else name, else MPC designation, and
    changed in place. Unmatched records keep None fields and fail apply_selection.
    """
    fields = [c for c in ('period', 'period_err', 'amplitude', 'quality') if c in summary.columns]
    rows   = summary[fields].to_dict('records')

    def first_row(col):   # several LCDB rows can share a key: first in file order
        index = {}
        for key, row in zip(summary[col], rows):
            index.setdefault(key, row)
        return index

    by_number, by_name, by_desig = first_row('Number'), first_row('Name'), first_row('Desig')

    matched = unmatched = 0
    clock   = timer()

    for rec in bar(records, 'join', unit='session', disable=not verbose):
        row = None
        num = (rec.object_number or '').strip().lstrip('0') or None
        if num and num != '0':
            row = by_number.get(num)

        if row is None:
            name = (rec.object_name or '').strip()
            if name:
                row = by_name.get(name)

        if row is None:
            desig = (rec.mpcdesig or '').strip()
            if desig:
                row = by_desig.get(desig)

        if row is None:
            unmatched += 1
            continue

        for attr in fields:
            if pd.notna(row[attr]):
                setattr(rec, attr, float(row[attr]) if attr != 'quality' else str(row[attr]))

        matched += 1

    if verbose:
        item(f'join: {matched:,} sessions matched to lcdb, {unmatched:,} not '
             f'(expected: lcdb covers only part of alcdef) ({clock})', progress=True)
    return records


def merge_by_asteroid(records: list[ALCDEFRecord],
                      verbose: bool = True) -> tuple[list[ALCDEFRecord], pd.DataFrame]:
    """collapse per-session records into one record per asteroid; returns (merged, drop log).

    Sessions are grouped by the object_id rule, then filtered in order:
      1. drop sessions without calibrated apparent magnitudes (DIFFERMAGS=TRUE or
         REDUCEDMAGS != NONE)
      2. keep the dominant photometric band by 15-min bin count
      3. keep the dominant observatory site by 15-min bin count
    15-min bins measure time coverage, which sets alias-breaking power; raw point
    counts would reward high-rate sessions.

    The first surviving session of each asteroid is changed in place and returned:
    its missing LCDB fields are filled from the first session that has them, and its
    data becomes the concatenated points with duplicate (jd, mag) rows removed,
    sorted by jd. The merged records are sorted by object_id. The drop log has one
    row per dropped session: object_id, lcblockid, sessiondate, n_points, magband,
    site_key, reason_category (calibration, band_minority, site_minority) and
    reason_detail.
    """
    from collections import defaultdict

    groups: dict[str, list[ALCDEFRecord]] = defaultdict(list)
    for rec in records:
        num = (rec.object_number or '').strip().lstrip('0')
        if num and num not in ('', '0'):
            key = f'num:{num}'
        elif (rec.object_name or '').strip():
            key = f'name:{rec.object_name.strip()}'
        elif (rec.mpcdesig or '').strip():
            key = f'desig:{rec.mpcdesig.strip()}'
        else:
            key = f'block:{rec.lcblockid}'
        groups[key].append(rec)

    merged = []
    total_dropped_sessions = 0
    total_dropped_pts      = 0
    session_drop_log: list[dict] = []

    def _log_drop(recs_to_drop, reason_fn, category: str):
        nonlocal total_dropped_sessions, total_dropped_pts
        for r in recs_to_drop:
            total_dropped_sessions += 1
            total_dropped_pts      += r.n_points
            session_drop_log.append({
                'object_id':       r.object_id,
                'lcblockid':       r.lcblockid,
                'sessiondate':     r.sessiondate,
                'n_points':        r.n_points,
                'magband':         r.magband,
                'site_key':        r.site_key,
                'reason_category': category,
                'reason_detail':   reason_fn(r),
            })

    clock = timer()
    for key, recs in bar(groups.items(), 'merge', total=len(groups), unit='ast', disable=not verbose):

        # 1. calibrated apparent magnitudes
        calibrated = [r for r in recs if r.is_calibrated]
        dropped    = [r for r in recs if not r.is_calibrated]
        _log_drop(dropped, lambda r: (
            'DIFFERMAGS=TRUE' if r.differmags else
            f'REDUCEDMAGS={r.reducedmags}' if r.reducedmags and
            r.reducedmags.upper() != 'NONE' else 'calibration fields missing'
        ), category='calibration')

        if not calibrated:
            continue

        # 2. dominant photometric band
        band_bins: dict[str, int] = {}
        band_groups: dict[str, list] = defaultdict(list)
        for r in calibrated:
            band = r.magband or 'UNKNOWN'
            band_groups[band].append(r)

        for band, band_recs in band_groups.items():
            all_jd = np.concatenate([r.data['jd'].values for r in band_recs
                                     if not r.data.empty], axis=0) \
                     if any(not r.data.empty for r in band_recs) else np.array([])
            band_bins[band] = _bin15_count(all_jd)

        # ties: first band in session order (deterministic, see load_alcdef_directory)
        dominant_band = max(band_bins, key=band_bins.__getitem__)

        if len(band_groups) > 1:
            for band, band_recs in band_groups.items():
                if band != dominant_band:
                    _log_drop(band_recs,
                              lambda r, b=band: f'BAND={b} (dominant={dominant_band}, '
                                                f'bins={band_bins[b]} vs {band_bins[dominant_band]})',
                              category='band_minority')
        calibrated = band_groups[dominant_band]

        # 3. dominant site, ties as for the band
        site_bins:   dict[str, int]  = {}
        site_groups: dict[str, list] = defaultdict(list)
        for r in calibrated:
            site_groups[r.site_key].append(r)

        for site, site_recs in site_groups.items():
            all_jd = np.concatenate([r.data['jd'].values for r in site_recs
                                     if not r.data.empty], axis=0) \
                     if any(not r.data.empty for r in site_recs) else np.array([])
            site_bins[site] = _bin15_count(all_jd)

        dominant_site = max(site_bins, key=site_bins.__getitem__)

        if len(site_groups) > 1:
            for site, site_recs in site_groups.items():
                if site != dominant_site:
                    _log_drop(site_recs,
                              lambda r, s=site: f'SITE={s} (dominant={dominant_site}, '
                                                f'bins={site_bins[s]} vs {site_bins[dominant_site]})',
                              category='site_minority')
        calibrated = site_groups[dominant_site]

        base = calibrated[0]
        for r in calibrated:
            for attr in ('period', 'period_err', 'amplitude', 'quality'):
                if getattr(base, attr) is None and getattr(r, attr) is not None:
                    setattr(base, attr, getattr(r, attr))

        frames = [r.data for r in calibrated if not r.data.empty]
        if frames:
            base.data = (pd.concat(frames, ignore_index=True)
                           .drop_duplicates(subset=['jd', 'mag'])
                           .sort_values('jd')
                           .reset_index(drop=True))
        merged.append(base)

    drop_log_df = pd.DataFrame(session_drop_log)
    total_pts   = sum(r.n_points for r in merged)
    if verbose:
        item(f'merge: {len(records):,} sessions -> {len(merged):,} asteroids, {total_pts:,} points '
             f'({total_pts // max(len(merged), 1):,} per asteroid) ({clock})', progress=True)
    if verbose and total_dropped_sessions:
        cat_summary = (
            drop_log_df.groupby('reason_category')
            .agg(sessions=('object_id', 'count'), points=('n_points', 'sum'))
            .sort_values('sessions', ascending=False)
        )
        item(f'merge, sessions dropped: {total_dropped_sessions:,} ({total_dropped_pts:,} points)', progress=True)
        for cat, row in cat_summary.iterrows():
            item(f"{cat:<20} {row['sessions']:>7,} sessions {row['points']:>10,} points", depth=2, progress=True)
    # the split and every per-asteroid seed key on position: order by id, not by file layout
    merged.sort(key=lambda r: r.object_id)
    return merged, drop_log_df


def apply_selection(
    records: list[ALCDEFRecord],
    p_min: Optional[float]          = None,
    p_max: Optional[float]          = None,
    min_points: Optional[int]       = None,
    min_amplitude: Optional[float]  = None,
    required_quality: Optional[str] = None,
    verbose: bool           = True,
) -> tuple[list[ALCDEFRecord], pd.DataFrame]:
    """coarse selection on period range (h), amplitude (mag), n_points and LCDB U code.

    Returns (selected records, rejection log). The log has one row per rejected
    record; reason_category is the first entry of a fixed keyword list found in the
    joined passes_selection messages, so it depends on their wording, and reasons
    holds every message.
    """
    selected, rejection_log = [], []

    _cat_keywords = [
        ('period_missing',    'period missing'),
        ('period_range',      'period'),
        ('n_points',          'n_points'),
        ('amplitude_missing', 'amplitude missing'),
        ('amplitude_low',     'amplitude'),
        ('quality',           'U='),
    ]

    def _primary_category(reasons_str: str) -> str:
        for cat, kw in _cat_keywords:
            if kw in reasons_str:
                return cat
        return 'other'

    for rec in records:
        ok, reasons = rec.passes_selection(
            p_min, p_max, min_points, min_amplitude, required_quality
        )
        if ok:
            selected.append(rec)
        else:
            rejection_log.append({
                'object_id': rec.object_id,
                'period_hr': rec.period,
                'n_points':  rec.n_points,
                'amplitude': rec.amplitude,
                'quality':   rec.quality,
                'reason_category': _primary_category('; '.join(reasons)),
                'reasons':   '; '.join(reasons),
            })

    if verbose:
        item(f'selection: {len(records):,} -> {len(selected):,} asteroids '
             f'({len(rejection_log):,} rejected):', progress=True)
        if rejection_log:
            cat_counts = pd.DataFrame(rejection_log)['reason_category'].value_counts()
            for cat, n in cat_counts.items():
                item(f'{cat:<20} {n:>7,}', depth=2, progress=True)

    return selected, pd.DataFrame(rejection_log)


def export_parquet(
    records: list[ALCDEFRecord],
    meta_path: str,
    phot_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """write records to two parquet files and return (meta_df, phot_df).

    meta_path: one row per asteroid with identifiers, mpccode, LCDB period (h),
    period error (h), amplitude (mag) and U code, magband, phase angle (deg), h_mag,
    pabl, pabb and n_points. phot_path: every photometric point (jd, mag, magerr)
    with object_id.
    """
    meta_rows = []
    phot_rows = []

    for rec in records:
        meta_rows.append({
            'object_id':    rec.object_id,
            'object_number':rec.object_number,
            'object_name':  rec.object_name,
            'mpcdesig':     rec.mpcdesig,
            'mpccode':      rec.mpccode,
            'period_hr':    rec.period,
            'period_err_hr':rec.period_err,
            'amplitude_mag':rec.amplitude,
            'quality':      rec.quality,
            'magband':      rec.magband,
            'phase_angle':  rec.phase_angle,
            'h_mag':        rec.h_mag,
            'pabl':         rec.pabl,
            'pabb':         rec.pabb,
            'n_points':     rec.n_points,
        })
        if not rec.data.empty:
            df_pts = rec.data.copy()
            df_pts['object_id'] = rec.object_id
            phot_rows.append(df_pts)

    meta_df = pd.DataFrame(meta_rows, columns=[
        'object_id', 'object_number', 'object_name', 'mpcdesig', 'mpccode',
        'period_hr', 'period_err_hr', 'amplitude_mag', 'quality', 'magband',
        'phase_angle', 'h_mag', 'pabl', 'pabb', 'n_points'])
    phot_df = (pd.concat(phot_rows, ignore_index=True)
               if phot_rows else
               pd.DataFrame(columns=['object_id', 'jd', 'mag', 'magerr']))
    if not records:   # nothing to coerce or report
        meta_df.to_parquet(meta_path, index=False)
        phot_df.to_parquet(phot_path, index=False)
        return meta_df, phot_df

    # None-filled columns are object dtype; coerce so parquet stores float
    for col in ('period_hr', 'period_err_hr', 'amplitude_mag', 'phase_angle',
                'h_mag', 'pabl', 'pabb'):
        meta_df[col] = pd.to_numeric(meta_df[col], errors='coerce')
    meta_df['n_points'] = meta_df['n_points'].astype(int)

    meta_df.to_parquet(meta_path, index=False)
    phot_df.to_parquet(phot_path, index=False)

    item(f'export: {len(meta_df):,} asteroids, {len(phot_df):,} photometric points', progress=True)
    return meta_df, phot_df