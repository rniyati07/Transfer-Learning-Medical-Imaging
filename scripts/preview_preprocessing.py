"""Preview training images and freeze visually reviewed preprocessing settings."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import HairSettings, decode_rgb, remove_hair, preprocess_rgb, resize_rgb

CLASSES = dict(zip(('akiec','bcc','bkl','df','mel','nv','vasc'),range(7)))


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path,obj):
    path.write_bytes((json.dumps(obj,indent=2,sort_keys=True)+'\n').encode('utf-8'))


def get_context():
    cfg=read_json(ROOT/'config/defaults.json')
    raw=(ROOT/cfg['paths']['dataset_root']).resolve()
    manifests=ROOT/cfg['paths']['manifests']; results=ROOT/cfg['paths']['results']
    summary=read_json(manifests/'split_summary.json')
    train_path=manifests/'train.csv'; mapping_path=manifests/'class_mapping.json'
    require(summary['status']=='PASSED' and summary['seed']==cfg['seed']==42,'Phase 3 not verified')
    require(digest(train_path)==summary['manifest_sha256']['train'],'Frozen training manifest changed')
    require(digest(mapping_path)==summary['class_mapping_sha256'],'Class mapping changed')
    require(read_json(mapping_path)==cfg['dataset']['class_mapping']==CLASSES,'Class mapping mismatch')
    require((cfg['input']['height'],cfg['input']['width'],cfg['input']['channels'])==(224,224,3),'Unexpected input shape')
    require(cfg['preprocessing']['resize_method']=='bilinear','Unexpected resize method')
    train=pd.read_csv(train_path,dtype=str,keep_default_na=False)
    require({'image_id','relative_path','file_sha256','split','dx','label_id','group_id'}<=set(train),'Train schema mismatch')
    require(train.split.eq('train').all() and train.image_id.is_unique,'Non-training or duplicate rows')
    require(set(train.dx)==set(CLASSES) and train.label_id.eq(train.dx.map(CLASSES).astype(str)).all(),'Invalid classes')
    require(len(train)==summary['splits']['train']['images'] and train.group_id.nunique()==summary['splits']['train']['groups'],'Train count mismatch')
    require(train.dx.value_counts().to_dict()==summary['splits']['train']['class_image_counts'],'Train class counts changed')
    return raw, results, train, summary['manifest_sha256']['train']


def checked_image(raw,row):
    path=(raw/row.relative_path).resolve()
    require(path.is_relative_to(raw),'Image path escapes dataset root')
    require(path.is_file() and digest(path)==row.file_sha256,f'Image hash mismatch: {row.image_id}')
    return decode_rgb(path)


def inspect_image(img,settings):
    original=img.copy(); processed,mask=remove_hair(img,settings,return_mask=True)
    again,again_mask=remove_hair(img,settings,return_mask=True)
    require(np.array_equal(processed,again) and np.array_equal(mask,again_mask),'Non-deterministic processing')
    require(np.array_equal(img,original),'Original image modified')
    require(processed.shape==img.shape and processed.dtype==np.uint8,'Invalid original-resolution result')
    require(mask.shape==img.shape[:2] and set(np.unique(mask))<={0,255},'Invalid binary mask')
    require(np.array_equal(img[mask==0],processed[mask==0]),'Unmasked pixels changed')
    if not mask.any(): require(np.array_equal(img,processed),'Empty mask not preserved')
    standard=preprocess_rgb(img)
    hair=preprocess_rgb(img,'hair_removal',settings)
    require(np.array_equal(hair,resize_rgb(processed)), 'Hair pipeline mismatch')
    require(all(x.shape==(224,224,3) and x.dtype==np.uint8 for x in (standard,hair)),'Invalid output shape/dtype')
    return processed,mask,standard,hair


def prepare(args,raw,results,train,train_hash):
    require(not (results/'preprocessing_config.json').exists(),'Configuration already frozen; do not overwrite')
    settings=HairSettings(kernel_size=args.kernel_size,threshold=args.threshold,inpaint_radius=args.radius,line_filter_length=args.line_filter_length)
    require(3<=args.sample_per_class<=min(train.dx.value_counts()),'Invalid sample count')
    stage=results/'preprocessing_stage'; stage.mkdir(parents=True,exist_ok=True)
    review=stage/'preprocessing_review.csv'; candidate=stage/'candidate.json'
    require(args.replace_preview or not review.exists(),'Preview exists; use --replace-preview only to intentionally redo review')
    records=[]; evaluated=[]
    for cls in CLASSES:
        pool=train[train.dx==cls].sort_values('image_id').sample(n=args.sample_per_class,random_state=42)
        scores=[]
        for row in pool.itertuples(index=False):
            img=checked_image(raw,row); _,mask,_,_=inspect_image(img,settings)
            pct=float(np.count_nonzero(mask)*100/mask.size)
            scores.append((pct,row.image_id,row)); evaluated.append({'image_id':row.image_id,'dx':cls,'mask_coverage_pct':pct})
        scores.sort(key=lambda s:(s[0],s[1]))
        for rank,i in [('low',0),('middle',len(scores)//2),('high',len(scores)-1)]:
            pct,_,row=scores[i]
            records.append({'image_id':row.image_id,'dx':cls,'group_id':row.group_id,'coverage_rank':rank,'mask_coverage_pct':pct,
                            'file_sha256':row.file_sha256,'hair_visible':'pending','decision':'pending','notes':''})
    frame=pd.DataFrame(records)
    figs=results/'figures'; figs.mkdir(parents=True,exist_ok=True)
    paths=[]; lookup=train.set_index('image_id',drop=False)
    # Four panels per example: original, binary mask, restored, final resized comparison.
    for rank in ('low','middle','high'):
        rows=frame[frame.coverage_rank==rank]
        fig,axes=plt.subplots(len(rows),5,figsize=(15,3.0*len(rows)),squeeze=False,layout='constrained')
        for axrow,r in zip(axes,rows.itertuples(index=False)):
            img=checked_image(raw,lookup.loc[r.image_id]); out,mask,std,hair=inspect_image(img,settings)
            for ax,data,title in zip(axrow,(img,mask,out,std,hair),('Original','Mask','Inpainted','Standard 224','Hair removal 224')):
                ax.imshow(data,cmap='gray' if data.ndim==2 else None,vmin=0 if data.ndim==2 else None,vmax=255 if data.ndim==2 else None)
                ax.set_title(title,fontsize=10); ax.axis('off')
            axrow[0].set_title(f'{r.dx.upper()} {r.image_id}\n{r.mask_coverage_pct:.2f}% mask',fontsize=10)
        fig.suptitle(f'Training-only preview: {rank} mask coverage in sampled class pool',fontsize=15)
        p=figs/f'preprocessing_{rank}.png'; fig.savefig(p,dpi=140); plt.close(fig); paths.append(p)
    frame.to_csv(review,index=False,lineterminator='\n')
    # Explicit empty-mask check on a uniform image; not a substitute for real hair-free review.
    uniform=np.full((48,64,3),150,dtype=np.uint8)
    out,mask,_,_=inspect_image(uniform,settings)
    require(not mask.any() and np.array_equal(out,uniform),'Uniform empty-mask smoke check failed')
    record={'stage':'4_preview','status':'REVIEW_REQUIRED','seed':42,'train_manifest_sha256':train_hash,
            'settings':asdict(settings),'input_size':[224,224,3],'resize_method':'bilinear','opencv_version':cv2.__version__,
            'sample_per_class':args.sample_per_class,'images_checked':len(evaluated),'sampled':evaluated,
            'review_records':records,'figure_sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in paths},
            'checks':{'deterministic':True,'binary_mask':True,'unmasked_pixels_preserved':True,'output_shape_dtype':True,'empty_mask':True},
            'limitations':['Mask coverage ranks do not establish hair presence','Black-hat can mask lesion structures','Direct resize changes aspect ratio']}
    write_json(candidate,record)
    print(f'PASS: {len(evaluated)} training images checked; 21 review examples')
    print('PASS: deterministic processing, RGB shape/dtype, binary masks, unchanged unmasked pixels, empty-mask check')
    print('PHASE 4 PREVIEW: REVIEW_REQUIRED'); print(review)


def finalize(raw,results,train,train_hash):
    out=results/'preprocessing_config.json'
    require(not out.exists(),'Preprocessing configuration already frozen')
    stage=results/'preprocessing_stage'; candidate_path=stage/'candidate.json'; review_path=stage/'preprocessing_review.csv'
    candidate=read_json(candidate_path); review=pd.read_csv(review_path,dtype=str,keep_default_na=False)
    require(candidate['status']=='REVIEW_REQUIRED' and candidate['train_manifest_sha256']==train_hash,'Stale preview')
    require(candidate['opencv_version']==cv2.__version__,'OpenCV changed since preview')
    for p,h in candidate['figure_sha256'].items(): require(digest(ROOT/p)==h,'Preview figure changed')
    old=pd.DataFrame(candidate['review_records']); keys=['image_id','dx','group_id','coverage_rank','file_sha256']
    require(len(review)==len(old)==21 and review.image_id.is_unique,'Unexpected review count')
    pd.testing.assert_frame_equal(review[keys].sort_values('image_id').reset_index(drop=True),old[keys].sort_values('image_id').reset_index(drop=True))
    expected=old.set_index('image_id').loc[review.image_id,'mask_coverage_pct'].to_numpy(dtype=float)
    require(np.allclose(review.mask_coverage_pct.astype(float),expected,rtol=0,atol=1e-9),'Coverage edited')
    require(review.decision.eq('acceptable').all(),'Complete visual review or revise candidate first')
    require(set(review.hair_visible)=={'yes','no'},'Review real examples both with and without visible hair; do not infer from mask coverage')
    require(review.notes.str.strip().ne('').all(),'Document visual observations for each row')
    settings=HairSettings(**candidate['settings']); lookup=train.set_index('image_id',drop=False)
    for row in review.itertuples(index=False):
        img=checked_image(raw,lookup.loc[row.image_id]); _,mask,_,_=inspect_image(img,settings)
        require(abs(np.count_nonzero(mask)*100/mask.size-float(row.mask_coverage_pct))<1e-9,'Mask changed')
    record={'stage':'4_medical_preprocessing','status':'PASSED','seed':42,'train_manifest_sha256':train_hash,
            'input_size':[224,224,3],'output_dtype':'uint8','output_range':[0,255],'resize_method':'bilinear',
            'standard':{'mode':'standard'},'hair_removal':{'mode':'hair_removal',**asdict(settings)},
            'opencv_version':cv2.__version__,'preprocessing_source_sha256':digest(ROOT/'src/preprocessing.py'),
            'candidate_sha256':digest(candidate_path),'review_sha256':digest(review_path),'figures':candidate['figure_sha256'],
            'checks':{**candidate['checks'],'visual_review_complete':True,'reviewed_training_images':len(review)},
            'limitations':candidate['limitations']+['Inpainting estimates pixels; no claim of restored tissue','Visual acceptance does not establish classification benefit; E07 measures it']}
    write_json(out,record); print('PHASE 4 FINALIZE: PASSED'); print(out)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['prepare','finalize']); p.add_argument('--kernel-size',type=int,default=13); p.add_argument('--threshold',type=int,default=20); p.add_argument('--radius',type=float,default=3.0); p.add_argument('--line-filter-length',type=int,default=0); p.add_argument('--sample-per-class',type=int,default=12); p.add_argument('--replace-preview',action='store_true'); args=p.parse_args()
    ctx=get_context()
    if args.mode=='prepare': prepare(args,*ctx)
    else: finalize(*ctx)

if __name__=='__main__': main()
