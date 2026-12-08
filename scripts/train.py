"""Phase 6: E01 scratch baseline. Smoke and full runs are isolated; no test loading."""
import argparse
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Set before TensorFlow import. This script is launched in its own process.
os.environ['CUDA_VISIBLE_DEVICES']='0'
import platform
import traceback
import cv2
import numpy as np
import tensorflow as tf
import sklearn
from src.data_pipeline import Pipeline, digest, read_json, require
from src.models import build_custom_cnn
from src.training import (compile_model, fit_and_verify, parameter_counts,
                          write_json, learning_curves)


def configure_runtime():
    gpus=tf.config.list_physical_devices('GPU')
    require(len(gpus)==1, 'Exactly one visible GPU required; enable Kaggle GPU accelerator')
    tf.config.experimental.set_memory_growth(gpus[0],True)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    tf.keras.mixed_precision.set_global_policy('float32')
    return tf.config.experimental.get_device_details(gpus[0])


def check_phase5(pipe):
    for env in ('local','kaggle'):
        report=read_json(ROOT/'results'/f'pipeline_smoke_{env}.json')
        require(report['status']=='PASSED' and report['environment']==env,'Phase 5 report not passed')
        require(report['tensorflow']==tf.__version__ and report['opencv']==cv2.__version__,'Runtime differs from verified Phase 5')
        require(report['manifest_sha256']=={s:pipe.summary['manifest_sha256'][s] for s in ('train','val')},'Manifest changed after Phase 5')
        for key,path in [('preprocessing_config_sha256','results/preprocessing_config.json'),('pipeline_config_sha256','config/pipeline.json')]:
            require(report[key]==digest(ROOT/path),f'{key} mismatch')
        require(report['training_test_guard_verified'] and report['test_loader_not_called'] and report['normalization_endpoints_verified'],'Phase 5 safeguards not passed')
        require(set(report['modes'])=={'standard','hair_removal'},'Missing Phase 5 preprocessing mode')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=['E01'],default='E01')
    p.add_argument('--dataset-root',type=Path,required=True)
    p.add_argument('--batch-size',type=int,choices=[16,32],default=32)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    cfg=read_json(ROOT/'config/training.json')
    require(cfg['seed']==42 and cfg['monitor']=='val_macro_f1' and cfg['mode']=='max','Training configuration changed')
    require(cfg['baseline']=={'architecture':'custom_cnn','max_epochs':25,'learning_rate':.001,'preprocessing':'standard','class_weighting':False},'E01 configuration changed')
    gpu=configure_runtime()
    pipe=Pipeline(ROOT,args.dataset_root)
    check_phase5(pipe)
    require(len(pipe.training_rows('train'))==7009 and len(pipe.training_rows('val'))==1502,'Unexpected partition sizes')
    name='E01_smoke' if args.smoke else 'E01'
    result_dir=ROOT/'results'/name; checkpoint=ROOT/'checkpoints'/f'{name}.keras'
    tracked=['src/preprocessing.py','src/data_pipeline.py','src/models.py','src/training.py','src/evaluation.py','scripts/train.py','config/training.json','config/pipeline.json','results/preprocessing_config.json','data/manifests/class_mapping.json','data/manifests/split_summary.json','data/manifests/train.csv','data/manifests/val.csv']
    hashes={f:digest(ROOT/f) for f in tracked}
    if not args.smoke:
        smoke=read_json(ROOT/'results/E01_smoke/validation_metrics.json')
        require(smoke['status']=='PASSED' and smoke['batch_size']==args.batch_size and smoke['input_sha256']==hashes,'Run a matching successful smoke check first')
    require(not result_dir.exists() and not checkpoint.exists(),f'Run artifacts already exist for {name}; preserve them before retrying')
    result_dir.mkdir(parents=True); checkpoint.parent.mkdir(parents=True,exist_ok=True)
    record={'experiment':name,'status':'RUNNING','seed':42,'batch_size':args.batch_size,
            'smoke':args.smoke,'training_policy':cfg,'input_sha256':hashes,'dataset_root':str(args.dataset_root),
            'versions':{'python':platform.python_version(),'tensorflow':tf.__version__,'keras':tf.keras.__version__,
                        'opencv':cv2.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__},
            'gpu':gpu,'tensorflow_build':dict(tf.sysconfig.get_build_info()),'deterministic_ops_requested':True,
            'precision':'float32','class_weight':None,'test_loader_called':False,'checkpoint':str(checkpoint.relative_to(ROOT))}
    try:
        write_json(result_dir/'config.json',record)
        train=pipe.training_dataset('train','standard',args.batch_size)
        val=pipe.training_dataset('val','standard',args.batch_size)
        expected=np.array([int(r['label_id']) for r in pipe.training_rows('val')],dtype=np.int32)
        epochs=cfg['baseline']['max_epochs']
        if args.smoke:
            train=train.take(2);val=val.take(2);expected=expected[:2*args.batch_size];epochs=2
        record.update({'epochs_requested':epochs,'validation_images':len(expected),
                       'train_batches':int(tf.data.experimental.cardinality(train)),
                       'validation_batches':int(tf.data.experimental.cardinality(val))})
        require(record['train_batches']==(2 if args.smoke else (7009+args.batch_size-1)//args.batch_size) and record['validation_batches']==(2 if args.smoke else (1502+args.batch_size-1)//args.batch_size),'Unexpected batch counts')
        model=build_custom_cnn();compile_model(model,cfg['baseline']['learning_rate'])
        counts=parameter_counts(model);require(counts['total']==111335,'Unexpected model parameter count')
        record['parameters']=counts;write_json(result_dir/'config.json',record)
        with (result_dir/'model_summary.txt').open('w',encoding='utf-8') as f:
            model.summary(print_fn=lambda line:f.write(line+'\n'))
        if args.smoke:
            x,y=next(iter(train))
            with tf.GradientTape() as tape:
                preds=model(x,training=False)
                loss=tf.keras.losses.sparse_categorical_crossentropy(y,preds)
                loss=tf.reduce_mean(loss)
            grads=tape.gradient(loss,model.trainable_weights)
            require(tuple(preds.shape)==(args.batch_size,7),'Incorrect output shape')
            require('GPU' in preds.device.upper(),'Forward pass did not run on GPU')
            np.testing.assert_allclose(np.asarray(preds).sum(1),1,atol=1e-5)
            require(all(g is not None and bool(tf.reduce_all(tf.math.is_finite(g))) for g in grads),'Missing/nonfinite gradients')
            require(any(bool(tf.reduce_any(g!=0)) for g in grads),'All gradients zero')
            before=[w.numpy().copy() for w in model.trainable_weights]
        metrics,history,_=fit_and_verify(model,train,val,expected,cfg,checkpoint,result_dir,epochs)
        if args.smoke:
            require(any(not np.array_equal(a,w.numpy()) for a,w in zip(before,model.trainable_weights)),'Weights did not update')
            metrics['gradient_and_weight_update_verified']=True
            metrics['smoke_only_not_comparable']=True
        else:
            require(metrics['images']==1502 and all(c['support']>0 for c in metrics['per_class'].values()),'Full validation incomplete')
        learning_curves(history,result_dir/'learning_curves.png')
        record['status']='PASSED';record['checkpoint_sha256']=digest(checkpoint)
        metrics.update({'status':'PASSED','experiment':name,'batch_size':args.batch_size,'parameters':counts,
                        'checkpoint_sha256':record['checkpoint_sha256'],'input_sha256':hashes,'test_loader_called':False})
        write_json(result_dir/'validation_metrics.json',metrics)
        write_json(result_dir/'config.json',record)
        print(f"{name} PASSED | best epoch {metrics['best_epoch']} | val macro-F1 {metrics['macro_f1']:.6f}")
        print(f"Saved {checkpoint} and {result_dir}")
    except Exception:
        record['status']='FAILED';record['error']=traceback.format_exc();write_json(result_dir/'config.json',record)
        raise

if __name__=='__main__':main()
