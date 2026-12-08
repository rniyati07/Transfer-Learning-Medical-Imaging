"""Generate pre-split EDA from the verified Phase 2C manifest."""
import json
from pathlib import Path
import sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.eda import digest, summarize, make_figures


def main():
    cfg=json.loads((ROOT/'config/defaults.json').read_text(encoding='utf-8-sig'))
    raw=ROOT/cfg['paths']['dataset_root']; results=ROOT/cfg['paths']['results']; manifest=ROOT/cfg['paths']['manifests']/'audited_images.csv'
    meta=raw/cfg['dataset']['metadata_filename']; audit=json.loads((results/'audit_summary.json').read_text())
    if digest(meta)!=audit['metadata_sha256'] or digest(manifest)!=audit['audited_manifest_sha256']:
        raise ValueError('Phase 2C input hash mismatch; investigate before proceeding')
    if audit['unresolved_pairs'] or audit['conflicting_groups'] or audit['unresolved_groups']:
        raise ValueError('Unresolved audit findings; review before EDA')
    source=pd.read_csv(meta); retained=pd.read_csv(manifest)
    stats=summarize(source,retained,cfg['dataset']['class_mapping'],audit)
    names,chosen=make_figures(source,retained,raw,results/'figures',stats,cfg['seed'])
    stats.update(stage='2D_eda',status='PASSED',metadata_sha256=digest(meta),audited_manifest_sha256=digest(manifest),seed=cfg['seed'],figure_files=['results/figures/'+n for n in names],representative_image_ids=chosen,limitations=['Metadata distributions are image-level, not patient-level','Pre-split descriptive EDA only; not used for tuning','No clinical diagnosis inferred from examples'])
    if stats['audited_manifest_sha256']!=audit['audited_manifest_sha256']:
        raise ValueError('Manifest changed during EDA')
    (results/'eda_summary.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(stats,indent=2)); print('PHASE 2D EDA: PASSED')

if __name__=='__main__': main()
