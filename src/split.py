"""Deterministic stratified group partitioning and leakage checks (Phase 3)."""
from hashlib import sha256
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = {c: i for i, c in enumerate(('akiec','bcc','bkl','df','mel','nv','vasc'))}
SPLITS = ('train','val','test')
RATIOS = dict(zip(SPLITS, (0.70, 0.15, 0.15)))
KEYS = ('image_id','lesion_id','group_id','file_sha256','pixel_sha256')
REQUIRED = set(KEYS) | {'dx','label_id','relative_path'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def validate_audited(df):
    require(REQUIRED <= set(df), f'Missing manifest columns: {REQUIRED - set(df)}')
    for col in REQUIRED:
        require(df[col].notna().all() and df[col].astype(str).str.strip().ne('').all(), f'Blank {col}')
    require(set(df.dx) == set(CLASSES), 'Expected all seven classes')
    require(df.label_id.astype(str).eq(df.dx.map(CLASSES).astype(str)).all(), 'Class mapping mismatch')
    for col in ('image_id','file_sha256','pixel_sha256','relative_path'):
        require(df[col].is_unique, f'Duplicate retained {col}')
    require(df.groupby('group_id').dx.nunique().eq(1).all(), 'Conflicting group labels')
    require(df.groupby('lesion_id').group_id.nunique().eq(1).all(), 'Lesion assigned to multiple groups')
    for col in ('file_sha256','pixel_sha256'):
        require(df[col].str.fullmatch(r'[0-9a-f]{64}').all(), f'Invalid {col}')
    require('split' not in df, 'Audited input already has split column')


def partition(df, seed=42):
    validate_audited(df)
    groups = df[['group_id','dx']].drop_duplicates().sort_values('group_id').reset_index(drop=True)
    train, rest = train_test_split(groups, test_size=0.30, random_state=seed, stratify=groups.dx)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed, stratify=rest.dx)
    return {name: df.loc[df.group_id.isin(g.group_id)].sort_values('image_id').assign(split=name).reset_index(drop=True)
            for name,g in zip(SPLITS,(train,val,test))}


def validate_splits(audited, parts, review):
    validate_audited(audited)
    require(set(parts) == set(SPLITS), 'Missing or extra partitions')
    for name, frame in parts.items():
        require('split' in frame and frame.split.eq(name).all(), f'Incorrect split label: {name}')
        require(set(frame.dx) == set(CLASSES), f'Missing class in {name}')
    combined = pd.concat([parts[n] for n in SPLITS], ignore_index=True)
    # Enforce exactly the original rows, not merely matching image IDs.
    pd.testing.assert_frame_equal(combined.drop(columns='split').sort_values('image_id').reset_index(drop=True),
                                  audited.sort_values('image_id').reset_index(drop=True), check_dtype=False)
    overlaps = {}
    for i,a in enumerate(SPLITS):
        for b in SPLITS[i+1:]:
            counts = {k: len(set(parts[a][k]) & set(parts[b][k])) for k in KEYS}
            require(not any(counts.values()), f'Leakage {a}/{b}: {counts}')
            overlaps[f'{a}_vs_{b}'] = counts
    lookup = combined.set_index('image_id', verify_integrity=True)
    require({'image_a','image_b','decision'} <= set(review), 'Review schema mismatch')
    require(review.decision.eq('confirmed').all(), 'Unresolved published review')
    for row in review.itertuples(index=False):
        require(row.image_a in lookup.index and row.image_b in lookup.index,
                'Published endpoint absent; reconcile excluded endpoint explicitly before splitting')
        a,b = lookup.loc[row.image_a], lookup.loc[row.image_b]
        require(a.group_id == b.group_id and a.split == b.split, f'Published duplicate leakage: {row.image_a}/{row.image_b}')
    return {'pairwise_overlap_counts': overlaps, 'published_pairs_checked': len(review),
            'published_pair_violations': 0, 'complete_coverage': True, 'all_classes_present': True}


def verify_source_links(audited, inventory):
    """Map excluded exact duplicates to retained identical content; verify original groups."""
    require(set(audited.image_id) <= set(inventory.image_id), 'Unknown retained ID')
    require(inventory.image_id.is_unique, 'Source inventory IDs not unique')
    lookup = audited.set_index('image_id')
    by_hash = {col: audited.set_index(col).group_id.to_dict() for col in ('file_sha256','pixel_sha256')}
    mapping = []
    for row in inventory.itertuples(index=False):
        candidates = {by_hash[col][getattr(row,col)] for col in by_hash if getattr(row,col) in by_hash[col]}
        if row.image_id in lookup.index:
            actual = lookup.loc[row.image_id]
            require(all(str(actual[k]) == str(getattr(row,k)) for k in ('lesion_id','dx','label_id','relative_path','file_sha256','pixel_sha256')), 'Retained source record changed')
            candidates.add(actual.group_id)
        require(len(candidates) == 1, f'Cannot resolve source image {row.image_id} uniquely (Phase 3 expects only exact exclusions)')
        mapping.append((row.lesion_id, next(iter(candidates))))
    require(pd.DataFrame(mapping,columns=['lesion_id','group_id']).groupby('lesion_id').group_id.nunique().eq(1).all(), 'Original lesion link broken')
    return len(inventory) - len(audited)


def summarize(audited, parts):
    total_groups = audited.group_id.nunique()
    source_counts = audited.dx.value_counts()
    stats, warnings = {}, []
    for name,frame in parts.items():
        counts = frame.dx.value_counts().reindex(CLASSES,fill_value=0)
        gc = frame.drop_duplicates('group_id').dx.value_counts().reindex(CLASSES,fill_value=0)
        image_ratio = len(frame)/len(audited)
        group_ratio = frame.group_id.nunique()/total_groups
        alloc = counts/source_counts.reindex(CLASSES)
        stats[name] = {'images':len(frame), 'groups':int(frame.group_id.nunique()),
                       'lesions':int(frame.lesion_id.nunique()), 'image_ratio':image_ratio,
                       'group_ratio':group_ratio, 'target_ratio':RATIOS[name],
                       'image_ratio_deviation_pp':100*(image_ratio-RATIOS[name]),
                       'class_image_counts':counts.to_dict(), 'class_group_counts':gc.to_dict(),
                       'class_image_allocation_ratios':alloc.to_dict(),
                       'class_image_allocation_deviation_pp':(100*(alloc-RATIOS[name])).to_dict()}
        if abs(image_ratio-RATIOS[name]) > .03:
            warnings.append(f'{name}: overall image allocation differs by >3 percentage points')
        for c,x in alloc.items():
            if abs(x-RATIOS[name]) > .10:
                warnings.append(f'{name}/{c}: class image allocation differs by >10 percentage points')
    return stats,warnings


def check_files(df, root):
    root = Path(root).resolve()
    for idx,row in enumerate(df.itertuples(index=False),1):
        p = Path(row.relative_path)
        full = (root/p).resolve()
        require(not p.is_absolute() and full.is_relative_to(root) and full.stem == row.image_id, f'Invalid path: {p}')
        require(full.is_file() and digest(full) == row.file_sha256, f'Missing or changed file: {p}')
        if idx % 2000 == 0:
            print(f'Checked {idx}/{len(df)} retained JPEG hashes', flush=True)
    return len(df)


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator='\n').encode('utf-8')
