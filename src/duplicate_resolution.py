"""Phase 2C: explicit duplicate review and deterministic group resolution."""
from hashlib import sha256
from pathlib import Path
import pandas as pd


class UnionFind:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def review_pairs(inventory, reference):
    """Map authors' published pairs to this exact audited inventory."""
    rows = inventory.set_index('image_id', verify_integrity=True)
    required = {'similarity', 'from_img', 'to_img'}
    if not required <= set(reference.columns):
        raise ValueError('Invalid reference columns')
    seen, pairs = set(), []
    for i, pair in enumerate(reference.to_dict('records'), 1):
        a, b = (Path(pair[k]).stem for k in ('from_img', 'to_img'))
        key = tuple(sorted((a, b)))
        if a == b or key in seen or a not in rows.index or b not in rows.index:
            raise ValueError(f'Invalid or unmapped published pair: {a}, {b}')
        seen.add(key)
        x, y = rows.loc[a], rows.loc[b]
        score = float(pair['similarity'])
        if not 0 <= score <= 1:
            raise ValueError(f'Invalid similarity: {score}')
        pairs.append(dict(pair_id=f'P{i:02}', image_a=a, image_b=b,
                          similarity=score, lesion_a=x.lesion_id, lesion_b=y.lesion_id,
                          dx_a=x.dx, dx_b=y.dx, path_a=x.relative_path, path_b=y.relative_path,
                          hash_a=x.file_sha256, hash_b=y.file_sha256,
                          label_match=bool(x.dx == y.dx), decision='pending', notes=''))
    return pd.DataFrame(pairs)


def resolve(inventory, review):
    """Group all related views BEFORE exact deduplication; quarantine conflicts."""
    df = inventory.copy().sort_values('image_id').reset_index(drop=True)
    if df.image_id.duplicated().any() or not df.integrity_ok.astype(str).str.lower().eq('true').all():
        raise ValueError('Resolve Phase 2B blocking issues first')
    for col in ('image_id', 'lesion_id', 'dx', 'file_sha256', 'pixel_sha256', 'relative_path'):
        if df[col].isna().any() or df[col].astype(str).str.strip().eq('').any():
            raise ValueError(f'Missing {col}')
    ids = df.image_id.tolist()
    groups, exact = UnionFind(ids), UnionFind(ids)
    issues = []

    def log(kind, image_id, detail, decision, reason):
        issues.append(dict(issue_type=kind, image_id=image_id, detail=detail,
                           decision=decision, reason=reason))

    for _, chunk in df.groupby('lesion_id'):
        first = chunk.image_id.iloc[0]
        for other in chunk.image_id.iloc[1:]:
            groups.union(first, other)
    for col in ('file_sha256', 'pixel_sha256'):
        for hash_value, chunk in df.groupby(col):
            members = chunk.image_id.tolist()
            if len(members) > 1:
                for other in members[1:]:
                    exact.union(members[0], other)
                    groups.union(members[0], other)
                log('exact_duplicate_' + col, members[0], ';'.join(members),
                    'group_link', f'{col}={hash_value}')
    unresolved = []
    for row in review.itertuples(index=False):
        if row.decision not in ('confirmed', 'unresolved') or not str(row.notes).strip():
            raise ValueError(f'{row.pair_id}: supply confirmed/unresolved and a review note')
        groups.union(row.image_a, row.image_b)
        if row.decision == 'unresolved':
            unresolved.append(row.image_a)
        log('published_duplicate', row.image_a, f'{row.pair_id}: {row.image_a};{row.image_b}',
            row.decision, str(row.notes))
    df['group_id'] = [groups.find(i) for i in ids]
    df['exact_id'] = [exact.find(i) for i in ids]
    conflicting = set(df.groupby('group_id').dx.nunique().loc[lambda s: s > 1].index)
    uncertain = {groups.find(i) for i in unresolved}
    quarantine = conflicting | uncertain
    excluded = set()
    for r in df.itertuples(index=False):
        if r.group_id in quarantine:
            reasons = []
            if r.group_id in conflicting:
                reasons.append('conflicting diagnoses in connected group')
            if r.group_id in uncertain:
                reasons.append('unresolved published duplicate relationship')
            excluded.add(r.image_id)
            log('quarantine', r.image_id, r.group_id, 'exclude', '; '.join(reasons))
    dedup_count = 0
    for _, chunk in df.loc[~df.image_id.isin(excluded)].groupby('exact_id'):
        members = sorted(chunk.image_id)
        for other in members[1:]:
            excluded.add(other)
            dedup_count += 1
            log('exact_duplicate_exclusion', other, members[0], 'exclude', 'Retain lexicographically first identical image')
    retained = df.loc[~df.image_id.isin(excluded)].drop(columns='exact_id').copy()
    assert len(retained) + len(excluded) == len(df)
    assert retained.groupby('group_id').dx.nunique().le(1).all()
    assert not retained.file_sha256.duplicated().any() and not retained.pixel_sha256.duplicated().any()
    assert retained.groupby('lesion_id').group_id.nunique().le(1).all()
    summary = dict(source_rows=len(df), retained_images=len(retained), excluded_images=len(excluded),
                   exact_duplicate_exclusions=dedup_count, quarantined_images=len(excluded)-dedup_count,
                   conflicting_groups=len(conflicting), unresolved_groups=len(uncertain),
                   retained_lesions=int(retained.lesion_id.nunique()), resolved_groups=int(retained.group_id.nunique()),
                   published_pairs=len(review), confirmed_pairs=int(review.decision.eq('confirmed').sum()),
                   unresolved_pairs=int(review.decision.eq('unresolved').sum()),
                   class_counts={str(k):int(v) for k,v in retained.dx.value_counts().items()})
    return retained, pd.DataFrame(issues, columns=['issue_type','image_id','detail','decision','reason']), summary
