"""Prepare visual review, then finalize a reconciled manifest; no raw file changes."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.duplicate_resolution import digest, review_pairs, resolve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare','finalize'])
    args = p.parse_args()
    config = json.loads((ROOT/'config/defaults.json').read_text(encoding='utf-8-sig'))
    raw = ROOT / config['paths']['dataset_root']
    results = ROOT / config['paths']['results']
    manifests = ROOT / config['paths']['manifests']
    stage = results/'audit_stage'
    inv_path = stage/'integrity_inventory.csv'
    ref_path = ROOT/'data/references/newly_discovered_duplicates.csv'
    review_path = stage/'duplicate_review.csv'
    summary = json.loads((stage/'integrity_summary.json').read_text())
    if summary['blocking_issue_count'] or summary['flagged_rows']:
        raise ValueError('Phase 2B blocking issues must be resolved first')
    if digest(raw/config['dataset']['metadata_filename']) != summary['metadata_sha256']:
        raise ValueError('Metadata changed; rerun Phase 2B')
    inventory = pd.read_csv(inv_path)
    if len(inventory) != summary['metadata_rows'] or inventory.image_id.nunique() != len(inventory):
        raise ValueError('Inventory count or ID mismatch')
    reference = pd.read_csv(ref_path)
    if len(reference) != 18:
        raise ValueError('Expected the 18 published HAM10000 pairs')
    expected = review_pairs(inventory, reference)
    for row in expected.itertuples(index=False):
        for rel, expected_hash in ((row.path_a,row.hash_a),(row.path_b,row.hash_b)):
            if digest(raw/rel) != expected_hash:
                raise ValueError(f'Reference image changed: {rel}; rerun Phase 2B')
    if args.mode == 'prepare':
        if review_path.exists():
            raise FileExistsError(f'{review_path} already exists; preserve your review or rename it before preparing again')
        for start in range(0, len(expected), 6):
            chunk = expected.iloc[start:start+6]
            fig, axes = plt.subplots(len(chunk),2,figsize=(10,3*len(chunk)),squeeze=False)
            for row, pair_axes in zip(chunk.itertuples(index=False), axes):
                for ax, rel, image_id, lesion, dx in zip(pair_axes, [row.path_a,row.path_b], [row.image_a,row.image_b], [row.lesion_a,row.lesion_b], [row.dx_a,row.dx_b]):
                    image = cv2.imread(str(raw/rel))
                    if image is None:
                        raise ValueError(f'Unreadable review image: {rel}')
                    ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                    ax.set_title(f'{row.pair_id} | {image_id} | {dx}\n{lesion}',fontsize=10)
                    ax.axis('off')
            fig.tight_layout()
            fig.savefig(stage/f'duplicate_pairs_{start+1:02}_{start+len(chunk):02}.png',dpi=130)
            plt.close(fig)
        expected.to_csv(review_path,index=False)
        print(expected[['pair_id','image_a','image_b','dx_a','dx_b','label_match']].to_string(index=False))
        print('Review the three contact sheets and fill decision/notes in:',review_path)
        print('No finalized manifest created.')
        return
    review = pd.read_csv(review_path,keep_default_na=False)
    # All columns except the explicit manual decision and note are immutable.
    fixed = [c for c in expected.columns if c not in ('decision','notes')]
    pd.testing.assert_frame_equal(review[fixed].reset_index(drop=True),expected[fixed].reset_index(drop=True),check_dtype=False,check_exact=False)
    if review.notes.astype(str).str.strip().eq('').any():
        raise ValueError('Every review row requires a note')
    retained, issues, counts = resolve(inventory,review)
    if set(retained.dx) != set(config['dataset']['class_mapping']):
        raise ValueError('Resolution removed an entire class; investigate before continuing')
    # Keep each resolution traceable to the original metadata row and image path.
    lookup = inventory.set_index('image_id')
    issues['source_row'] = issues.image_id.map(lookup.source_row)
    issues['relative_path'] = issues.image_id.map(lookup.relative_path)
    issues['severity'] = 'resolved'
    original_issues = pd.read_csv(stage/'integrity_issues.csv',keep_default_na=False)
    original_issues['decision'] = 'reviewed_in_resolution'
    original_issues['reason'] = 'See exact hash link and exclusion records below'
    all_issues = pd.concat([original_issues,issues],ignore_index=True,sort=False)
    manifests.mkdir(parents=True,exist_ok=True)
    out = manifests/'audited_images.csv'
    retained.to_csv(out,index=False)
    all_issues.to_csv(manifests/'audit_issues.csv',index=False)
    final = dict(stage='2C_duplicate_resolution',status='RESOLVED_PENDING_EDA_AND_FINAL_VERIFICATION',
                 **counts, metadata_sha256=summary['metadata_sha256'],inventory_sha256=digest(inv_path),
                 reference_sha256=digest(ref_path),review_sha256=digest(review_path),
                 audited_manifest_sha256=digest(out),provenance=summary['provenance'],
                 duplicate_reference='https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets/blob/main/DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles/newly_discovered_duplicates.csv',
                 limitations=['No patient-level separation claim','Unknown duplicates may remain','Published pairs reviewed against local release'],raw_files_deleted=False)
    (results/'audit_summary.json').write_text(json.dumps(final,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(final,indent=2))


if __name__ == '__main__':
    main()
