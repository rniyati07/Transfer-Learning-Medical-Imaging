import numpy as np
import pytest
from src.evaluation import classification_metrics


def test_perfect_metrics():
    y=np.arange(7);m=classification_metrics(y,np.eye(7))
    assert m['accuracy']==m['macro_f1']==m['balanced_accuracy']==m['macro_ovr_auc']==1


def test_majority_metrics():
    y=np.arange(7);p=np.zeros((7,7));p[:,5]=1
    m=classification_metrics(y,p)
    assert m['accuracy']==pytest.approx(1/7)
    assert m['balanced_accuracy']==pytest.approx(1/7)
    assert m['macro_f1']==pytest.approx(1/28)
    assert m['macro_ovr_auc']==pytest.approx(.5)


def test_bad_probabilities():
    p=np.eye(7);p[0,0]=np.nan
    with pytest.raises(ValueError):classification_metrics(np.arange(7),p)
    with pytest.raises(ValueError):classification_metrics(np.arange(7),np.ones((7,7)))


def test_absent_class_auc():
    m=classification_metrics(np.array([0,0]),np.eye(7)[[0,0]])
    assert m['macro_ovr_auc'] is None and m['auc_undefined_reason']
    assert m['per_class']['nv']['support']==0


def test_model_forward_and_reload(tmp_path):
    import tensorflow as tf
    from src.models import build_custom_cnn
    from src.training import parameter_counts,compile_model
    tf.keras.utils.set_random_seed(42)
    m=build_custom_cnn();compile_model(m,.001)
    assert parameter_counts(m)=={'total':111335,'trainable':110887,'non_trainable':448}
    x=tf.ones((2,224,224,3))*127.5;y=tf.constant([0,1])
    norm=tf.keras.Model(m.input,m.get_layer('input_rescale').output)
    np.testing.assert_allclose(norm(x),.5,atol=1e-6)
    before=m.trainable_weights[-1].numpy().copy()
    loss=m.train_on_batch(x,y)
    assert np.isfinite(loss).all()
    assert not np.array_equal(before,m.trainable_weights[-1].numpy())
    p=m(x,training=False).numpy();assert p.shape==(2,7)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    path=tmp_path/'model.keras';m.save(path)
    q=tf.keras.models.load_model(path,compile=False)(x,training=False)
    np.testing.assert_allclose(p,q,atol=1e-6,rtol=1e-5)


def test_callback_selection_and_reload(tmp_path):
    import tensorflow as tf
    from src.training import compile_model,fit_and_verify
    tf.keras.utils.set_random_seed(42)
    # Small fixture with seven labels, deterministic validation order.
    x=np.eye(7,dtype=np.float32);y=np.arange(7,dtype=np.int32)
    ds=tf.data.Dataset.from_tensor_slices((x,y)).batch(7)
    opt=tf.data.Options();opt.threading.private_threadpool_size=1;ds=ds.with_options(opt)
    inputs=tf.keras.Input((7,));m=tf.keras.Model(inputs,tf.keras.layers.Dense(7,activation='softmax')(inputs))
    compile_model(m,.001)
    cfg={'early_stopping_patience':5,'lr_reduction_patience':2,'lr_reduction_factor':.5,'min_learning_rate':1e-7}
    metrics,records,_=fit_and_verify(m,ds,ds,y,cfg,tmp_path/'best.keras',tmp_path,3)
    scores=[r['val_macro_f1'] for r in records]
    assert metrics['best_epoch']==int(np.argmax(scores))+1
    assert metrics['macro_f1']==max(scores)
    assert metrics['checkpoint_reloaded']
