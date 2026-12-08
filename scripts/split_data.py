"""Create or verify fixed Phase 3 manifests. Never overwrite an existing split."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.split import (CLASSES, SPLITS, RATIOS, require, digest, read_csv, partition,
                       validate_splits, verify_source_links, summarize, check_files, csv_bytes)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def json_bytes(obj):
    return (json.dumps(obj,indent=2,sort_keys=True)+'\n').encode('utf-8')


def plot_counts(stats,path):
    fig, axes = plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax, key, title in zip(axes,('class_image_counts','class_group_counts'),('Images per class','Resolved groups per class')):
        pd.DataFrame({n:stats[n][key] for n in SPLITS}).reindex(CLASSES).plot.bar(ax=ax,rot=0)
        ax.set_title(title); ax.set_ylabel('Count'); ax.set_xlabel('Class'); ax.grid(axis='y',alpha=.2)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',nargs='?',default='create',choices=['create','verify'])
    args=p.parse_args()
    cfg=read_json(ROOT/'config/defaults.json')
    require(cfg['seed']==42 and cfg['dataset']['class_mapping']==CLASSES and cfg['dataset']['split_ratios']==RATIOS, 'Config differs from approved Phase 3 settings')
    raw=ROOT/cfg['paths']['dataset_root']; results=ROOT/cfg['paths']['results']; folder=ROOT/cfg['paths']['manifests']
    stage=results/'audit_stage'; audit_path=results/'audit_summary.json'; eda_path=results/'eda_summary.json'
    audit=read_json(audit_path); eda=read_json(eda_path)
    paths={'metadata_sha256':raw/cfg['dataset']['metadata_filename'], 'audited_manifest_sha256':folder/'audited_images.csv',
           'inventory_sha256':stage/'integrity_inventory.csv','review_sha256':stage/'duplicate_review.csv',
           'reference_sha256':ROOT/'data/references/newly_discovered_duplicates.csv'}
    for key,path in paths.items():
        require(digest(path)==audit[key], f'Phase 2 hash mismatch: {path}')
    require(eda['status']=='PASSED' and all(eda[k]==audit[k] for k in ('metadata_sha256','audited_manifest_sha256')), 'EDA not verified against same audit')
    require(all(audit[k]==0 for k in ('conflicting_groups','unresolved_groups','unresolved_pairs','quarantined_images')), 'Resolve Phase 2 blockers first')
    df=read_csv(paths['audited_manifest_sha256']); inv=read_csv(paths['inventory_sha256']); review=read_csv(paths['review_sha256']); meta=read_csv(paths['metadata_sha256'])
    require(len(df)==audit['retained_images'] and df.group_id.nunique()==audit['resolved_groups'] and df.lesion_id.nunique()==audit['retained_lesions'] and df.dx.value_counts().to_dict()==audit['class_counts'], 'Audit totals mismatch')
    require(len(inv)==len(meta)==audit['source_rows'] and set(inv.image_id)==set(meta.image_id) and meta.image_id.is_unique, 'Source reconciliation failed')
    require(len(review)==audit['published_pairs']==audit['confirmed_pairs']==18, 'Published review count mismatch')
    ref=read_csv(paths['reference_sha256'])
    expected={tuple(sorted((Path(a).stem,Path(b).stem))) for a,b in zip(ref.from_img,ref.to_img)}
    actual={tuple(sorted((a,b))) for a,b in zip(review.image_a,review.image_b)}
    require(expected==actual and len(expected)==18, 'Published reference/review pair mismatch')
    require(verify_source_links(df,inv)==audit['exact_duplicate_exclusions']==audit['excluded_images'], 'Exact exclusion reconciliation failed')
    parts=partition(df,seed=42); checks=validate_splits(df,parts,review)
    stats,warnings=summarize(df,parts)
    print(pd.DataFrame({n:stats[n]['class_image_counts'] for n in SPLITS}).reindex(CLASSES).to_string())
    for n,s in stats.items(): print(f"{n}: {s['images']} images ({s['image_ratio']:.2%}), {s['groups']} groups ({s['group_ratio']:.2%})")
    require(not warnings, 'Distribution review required before freezing: '+'; '.join(warnings))
    filenames={n:folder/f'{n}.csv' for n in SPLITS}; mapping=folder/'class_mapping.json'; summary=folder/'split_summary.json'
    generated={filenames[n]:csv_bytes(parts[n]) for n in SPLITS}; generated[mapping]=json_bytes(CLASSES)
    if args.mode=='create':
        require(not any(x.exists() for x in [*generated,summary]), 'Split artifacts already exist; run verify instead. Do not overwrite the fixed split.')
    else:
        old=read_json(summary)
        require(old['status']=='PASSED' and old['sklearn_version']==sklearn.__version__, 'Use the recorded scikit-learn version to verify regeneration')
        for path,blob in generated.items():
            require(path.read_bytes()==blob, f'Frozen artifact differs from deterministic regeneration: {path}')
        require(old['manifest_sha256']=={n:digest(filenames[n]) for n in SPLITS} and old['class_mapping_sha256']==digest(mapping), 'Stored split hash mismatch')
        require(old['audit_input_sha256']=={k:digest(v) for k,v in paths.items()}, 'Frozen audit provenance mismatch')
    checked=check_files(df,raw)
    print(f'PASS: {checked} retained file hashes match Phase 2 inventory')
    print('PASS: all retained rows assigned once; all seven classes present in each split')
    print('PASS: zero image, lesion, group, file-hash and pixel-hash overlap')
    print('PASS: all 18 published duplicate links preserved; excluded exact duplicates reconciled')
    if args.mode=='create':
        again=partition(df.sample(frac=1,random_state=1),seed=42)
        require(all(csv_bytes(again[n])==generated[filenames[n]] for n in SPLITS), 'Split regeneration failed')
        folder.mkdir(parents=True,exist_ok=True)
        for path,blob in generated.items(): path.write_bytes(blob)
        figure=results/'figures/split_01_class_distribution.png'
        plot_counts(stats,figure)
        record={'stage':'3_group_partitioning','status':'PASSED','seed':42,'target_ratios':RATIOS,
                'policy':'Sorted resolved group IDs; stratified 70:30 then 50:50 remainder; no image-level reshuffling',
                'sklearn_version':sklearn.__version__,'pandas_version':pd.__version__,
                'retained_images':len(df),'resolved_groups':int(df.group_id.nunique()),'splits':stats,
                'audit_input_sha256':{k:digest(v) for k,v in paths.items()}, 'audit_summary_sha256':digest(audit_path),
                'eda_summary_sha256':digest(eda_path),'audit_provenance':audit['provenance'],
                'manifest_sha256':{n:digest(filenames[n]) for n in SPLITS},'class_mapping_sha256':digest(mapping),
                'checks':{**checks,'retained_file_hashes_checked':checked,'exact_excluded_sources_reconciled':audit['excluded_images'],'regeneration_byte_identical':True},
                'distribution_review':{'overall_image_allocation_threshold_pp':3,'per_class_image_allocation_threshold_pp':10,'warnings':warnings},
                'figure':figure.relative_to(ROOT).as_posix(), 'figure_sha256':digest(figure),
                'test_policy':'Training and model selection use train/val only; test evaluation reserved for Phase 10.',
                'limitations':['No patient-level disjointness claim','Unknown duplicates may remain','Group stratification approximates image ratios']}
        summary.write_bytes(json_bytes(record))
    else:
        require(old['audit_summary_sha256']==digest(audit_path) and old['eda_summary_sha256']==digest(eda_path), 'Audit or EDA report changed')
        require(digest(ROOT/old['figure'])==old['figure_sha256'], 'Split figure missing or changed')
    print('PASS: deterministic split regeneration and hash verification')
    print('PHASE 3 '+args.mode.upper()+': PASSED')
    print('Summary:',summary)

if __name__=='__main__': main()
