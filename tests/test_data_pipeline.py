import csv
from collections import Counter
import numpy as np
import pytest
from src.data_pipeline import CLASSES, class_weights, read_frozen_split, digest, model_normalization, augmentation_layer, read_json, Pipeline


def test_weights():
    rows=[{'split':'train','label_id':i} for i in range(7) for _ in range(i+1)]
    w=class_weights(rows)
    assert w[0]==4 and w[6]==4/7
    assert sum(w[r['label_id']] for r in rows)==pytest.approx(len(rows))
    with pytest.raises(ValueError): class_weights(rows+[{'split':'val','label_id':0}])


def test_frozen_manifest(tmp_path):
    p=tmp_path/'train.csv'
    rows=[{'split':'train','dx':c,'label_id':i,'image_id':str(i)} for c,i in CLASSES.items()]
    with p.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    summary={'manifest_sha256':{'train':digest(p)},'splits':{'train':{'images':7,'class_image_counts':dict(Counter(CLASSES.keys()))}}}
    assert len(read_frozen_split(tmp_path,'train',summary))==7
    p.write_text('changed')
    with pytest.raises(ValueError,match='hash mismatch'): read_frozen_split(tmp_path,'train',summary)


def test_test_guard():
    pipe=Pipeline.__new__(Pipeline)
    with pytest.raises(ValueError,match='prohibits'): pipe.training_rows('test')
    with pytest.raises(ValueError,match='lock'): pipe.final_test_dataset()


def test_normalization():
    tf=pytest.importorskip('tensorflow')
    x=tf.constant([0.,127.5,255.])
    for name,target in [('custom_cnn',[0,.5,1]),('mobilenetv2',[-1,0,1]),('efficientnetb0',[0,127.5,255])]:
        np.testing.assert_allclose(model_normalization(name)(x),target,atol=1e-6)


def test_augmentation_boundary():
    tf=pytest.importorskip('tensorflow')
    from pathlib import Path
    cfg=read_json(Path(__file__).resolve().parents[1]/'config/pipeline.json')
    x=tf.reshape(tf.linspace(0.,255.,224*224*3),[1,224,224,3])
    layer=augmentation_layer(cfg)
    np.testing.assert_array_equal(layer(x,training=False),x)
    y=layer(x,training=True)
    assert y.shape==x.shape and not np.array_equal(x,y)
    assert np.isfinite(y).all()
