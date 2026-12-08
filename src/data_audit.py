"""Phase 2B: non-destructive, streaming integrity inventory; no split or exclusions."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLASSES = {c: i for i, c in enumerate(('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'))}
ISSUE_COLUMNS = ['issue_type', 'image_id', 'source_row', 'relative_path', 'detail', 'severity']


def inspect_image(path):
    raw = path.read_bytes()
    file_hash = sha256(raw).hexdigest()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('Image is not a decodable three-channel uint8 image')
    if not raw.startswith(b'\xff\xd8'):
        raise ValueError('File is not a JPEG')
    # Decode to RGB consistently; include shape in the decoded-content hash.
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixel_hash = sha256(str(rgb.shape).encode() + b'\0' + rgb.tobytes()).hexdigest()
    return dict(file_sha256=file_hash, pixel_sha256=pixel_hash,
                width=int(rgb.shape[1]), height=int(rgb.shape[0]), channels=3)


def audit_integrity(root, metadata_filename='HAM10000_metadata.csv'):
    root = Path(root).resolve()
    metadata = root / metadata_filename
    df = pd.read_csv(metadata, dtype={'image_id': 'string', 'lesion_id': 'string', 'dx': 'string'})
    required = {'image_id', 'lesion_id', 'dx'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing metadata columns: {sorted(required - set(df.columns))}')
    issues, records = [], []
    files = defaultdict(list)
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg'}:
            files[path.stem].append(path)
    def issue(kind, image_id='', row='', path='', detail='', severity='review'):
        issues.append(dict(issue_type=kind, image_id=image_id, source_row=row,
                           relative_path=path, detail=detail, severity=severity))
    def clean(value):
        return '' if pd.isna(value) else str(value)
    image_ids = df.image_id.map(clean)
    lesion_ids = df.lesion_id.map(clean)
    labels = df.dx.map(clean)
    duplicate_ids = set(image_ids[image_ids.duplicated(keep=False)])
    conflict_lesions = set(pd.DataFrame({'lesion_id': lesion_ids, 'dx': labels})
                           .query("lesion_id != ''").groupby('lesion_id').dx.nunique().loc[lambda x: x > 1].index)
    # Read every discovered JPEG once, including unexpected files. Keep only scalar results.
    inspected = {}
    for index, paths in enumerate(files.values(), 1):
        for path in paths:
            rel = path.relative_to(root).as_posix()
            try:
                inspected[rel] = inspect_image(path)
            except (OSError, ValueError, cv2.error) as exc:
                inspected[rel] = None
                issue('invalid_image', path.stem, path=rel, detail=str(exc), severity='blocking')
        if index % 1000 == 0:
            print(f'Inspected {index}/{len(files)} filename IDs', flush=True)
    known_ids = set(image_ids)
    for image_id, paths in files.items():
        if image_id not in known_ids:
            for path in paths:
                issue('extra_image', image_id, path=path.relative_to(root).as_posix())
        if len(paths) > 1:
            issue('multiple_image_paths', image_id, detail='; '.join(p.relative_to(root).as_posix() for p in paths), severity='blocking')
    for i, original in enumerate(df.to_dict('records'), 1):
        image_id, lesion_id, dx = (clean(original[k]) for k in ('image_id','lesion_id','dx'))
        row = dict(original, source_row=i, image_id=image_id, lesion_id=lesion_id,
                   dx=dx, label_id=CLASSES.get(dx), relative_path='', file_sha256='', pixel_sha256='',
                   width=None, height=None, channels=None, integrity_ok=False)
        reasons = []
        if not image_id.strip() or not lesion_id.strip() or dx not in CLASSES:
            reasons.append('missing_or_invalid_required_field')
        if image_id in duplicate_ids:
            reasons.append('duplicate_metadata_id')
        if lesion_id in conflict_lesions:
            reasons.append('lesion_label_conflict')
        paths = files.get(image_id, [])
        if len(paths) != 1:
            reasons.append('missing_image' if not paths else 'ambiguous_image_path')
        else:
            rel = paths[0].relative_to(root).as_posix()
            row['relative_path'] = rel
            if inspected[rel] is None:
                reasons.append('invalid_image_reference')
            else:
                row.update(inspected[rel])
        for reason in reasons:
            issue(reason, image_id, i, row['relative_path'], severity='blocking')
        row['integrity_ok'] = not reasons
        records.append(row)
    inventory = pd.DataFrame(records)
    # Flag duplicates, do not merge, remove or assign resolved groups until Phase 2C.
    duplicate_counts = {}
    for key in ('file_sha256', 'pixel_sha256'):
        groups = defaultdict(list)
        for rel, info in inspected.items():
            if info:
                groups[info[key]].append(rel)
        duplicate_counts[key] = sum(len(paths) > 1 for paths in groups.values())
        for digest, paths in groups.items():
            if len(paths) > 1:
                issue('duplicate_' + key, detail=f'{digest}: ' + '; '.join(paths))
    issues_df = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    summary = {
        'stage': '2B_integrity_only', 'status': 'REVIEW_REQUIRED' if issues else 'INTEGRITY_CHECKS_PASSED',
        'metadata_sha256': sha256(metadata.read_bytes()).hexdigest(),
        'metadata_rows': len(df), 'unique_image_ids': int(df.image_id.nunique()),
        'unique_lesion_ids': int(df.lesion_id.nunique()),
        'jpeg_files': len(inspected), 'readable_rgb_images': sum(v is not None for v in inspected.values()),
        'integrity_ok_rows': sum(bool(r['integrity_ok']) for r in records),
        'flagged_rows': sum(not r['integrity_ok'] for r in records),
        'class_counts': {str(k): int(v) for k,v in df.dx.value_counts().items()},
        'missing_values': {str(k): int(v) for k,v in df.isna().sum().items()},
        'issue_counts': {str(k): int(v) for k,v in issues_df.issue_type.value_counts().items()},
        'blocking_issue_count': int((issues_df.severity == 'blocking').sum()),
        'duplicate_hash_group_counts': duplicate_counts,
        'known_cross_lesion_duplicate_review': 'PENDING_PHASE_2C',
        'final_retained_count': None,
        'provenance': {'dataset': 'HAM10000', 'source': 'https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000', 'paper': 'https://doi.org/10.1038/sdata.2018.161'},
    }
    assert summary['integrity_ok_rows'] + summary['flagged_rows'] == len(df)
    return inventory, issues_df, summary
