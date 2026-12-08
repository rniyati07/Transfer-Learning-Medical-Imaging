"""Phase 5 smoke check, train/validation only, local or Kaggle."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import tensorflow as tf
import cv2
from src.data_pipeline import Pipeline, class_weights, model_normalization, require, digest, read_json
from src.preprocessing import load_processed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root',type=Path)
    p.add_argument('--environment',choices=['local','kaggle'],default='local')
    p.add_argument('--batch-size',type=int,choices=[16,32],default=32)
    args=p.parse_args()
    defaults=read_json(ROOT/'config/defaults.json')
    raw=args.dataset_root or ROOT/defaults['paths']['kaggle_dataset_root' if args.environment=='kaggle' else 'dataset_root']
    tf.keras.utils.set_random_seed(42)
    pipe=Pipeline(ROOT,raw)
    rows=pipe.training_rows('train'); val=pipe.training_rows('val')
    info={}
    for mode in ('standard','hair_removal'):
        print(f'Checking {mode} (train and validation JPEG hashes)...',flush=True)
        tr=pipe.training_dataset('train',mode,args.batch_size)
        va=pipe.training_dataset('val',mode,args.batch_size)
        x,y=next(iter(tr)); vx,vy=next(iter(va)); vx2,vy2=next(iter(va))
        for a,b in ((x,y),(vx,vy)):
            require(tuple(a.shape)==(args.batch_size,224,224,3) and a.dtype==tf.float32, 'Bad input shape/dtype')
            require(tuple(b.shape)==(args.batch_size,) and b.dtype==tf.int32, 'Bad label shape/dtype')
            require(bool(tf.reduce_all(tf.math.is_finite(a))) and float(tf.reduce_min(a))>=0 and float(tf.reduce_max(a))<=255, 'Bad pixel range')
            require(int(tf.reduce_min(b))>=0 and int(tf.reduce_max(b))<=6, 'Bad labels')
        np.testing.assert_array_equal(vx,vx2); np.testing.assert_array_equal(vy,vy2)
        np.testing.assert_array_equal(vy,[int(r['label_id']) for r in val[:args.batch_size]])
        # Compare with deterministic preprocessing of original manifest rows.
        for j,path in enumerate(pipe._paths(val[:args.batch_size])):
            expected=load_processed(path,mode,pipe.settings if mode=='hair_removal' else None)
            np.testing.assert_array_equal(vx[j],expected.astype(np.float32))
        require(int(tf.data.experimental.cardinality(tr))==(len(rows)+args.batch_size-1)//args.batch_size,'Train batch count mismatch')
        require(int(tf.data.experimental.cardinality(va))==(len(val)+args.batch_size-1)//args.batch_size,'Val batch count mismatch')
        info[mode]={'train_shape':x.shape.as_list(),'validation_shape':vx.shape.as_list(),'train_batches':int(tf.data.experimental.cardinality(tr)), 'validation_batches':int(tf.data.experimental.cardinality(va)), 'train_batch_range':[float(tf.reduce_min(x)),float(tf.reduce_max(x))], 'validation_batch_range':[float(tf.reduce_min(vx)),float(tf.reduce_max(vx))], 'validation_order_and_unaugmented_pixels_verified':True}
        print(f'PASS: {mode}: {info[mode]}',flush=True)
    endpoints=tf.constant([0.,127.5,255.])
    for arch,target in [('custom_cnn',[0.,.5,1.]),('mobilenetv2',[-1.,0.,1.]),('efficientnetb0',[0.,127.5,255.])]:
        np.testing.assert_allclose(model_normalization(arch)(endpoints),target,atol=1e-6)
    weights=class_weights(rows)
    require(abs(sum(weights[int(r['label_id'])] for r in rows)-len(rows))<1e-6,'Weight calculation mismatch')
    try:
        pipe.training_dataset('test')
    except ValueError:
        pass
    else:
        raise AssertionError('Test guard failed')
    report={'stage':'5_pipeline_smoke','status':'PASSED','environment':args.environment,'tensorflow':tf.__version__,'opencv':cv2.__version__,'batch_size':args.batch_size,'train_images':len(rows),'validation_images':len(val),'manifest_sha256':{s:pipe.summary['manifest_sha256'][s] for s in ('train','val')},'preprocessing_config_sha256':digest(ROOT/'results/preprocessing_config.json'),'pipeline_config_sha256':digest(ROOT/'config/pipeline.json'),'normalization_endpoints_verified':True,'test_loader_not_called':True,'training_test_guard_verified':True,'class_weights':weights,'modes':info}
    dest=ROOT/'results'/f'pipeline_smoke_{args.environment}.json';dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS: normalization contract, training-only class weights and test guard')
    print('PHASE 5 PIPELINE SMOKE: PASSED');print(dest)

if __name__=='__main__': main()
