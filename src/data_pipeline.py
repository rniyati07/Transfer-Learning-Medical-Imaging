"""Phase 5: fixed-manifest, streaming train/validation input. No test loading in training API."""
from pathlib import Path
from hashlib import sha256
import json
import csv
from collections import Counter
import numpy as np
from src.preprocessing import HairSettings, load_processed

CLASSES = {c:i for i,c in enumerate(('akiec','bcc','bkl','df','mel','nv','vasc'))}


def digest(path):
    with Path(path).open('rb') as f:
        return sha256(f.read()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_frozen_split(folder, split, summary):
    folder = Path(folder)
    require(split in ('train','val','test'), 'Unknown split')
    path = folder / (split + '.csv')
    require(digest(path) == summary['manifest_sha256'][split], f'Frozen manifest hash mismatch: {path}')
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == summary['splits'][split]['images'], 'Incorrect split length')
    require(len({r['image_id'] for r in rows}) == len(rows), 'Duplicate image IDs')
    require(all(r['split'] == split and r['dx'] in CLASSES and int(r['label_id']) == CLASSES[r['dx']] for r in rows), 'Wrong split or label')
    require(dict(Counter(r['dx'] for r in rows)) == summary['splits'][split]['class_image_counts'], 'Class count mismatch')
    return rows


def class_weights(train_rows):
    require(all(r['split'] == 'train' for r in train_rows), 'Weights require training rows only')
    counts = Counter(int(r['label_id']) for r in train_rows)
    require(set(counts) == set(CLASSES.values()), 'All seven training classes required')
    return {i:len(train_rows)/(7*counts[i]) for i in sorted(counts)}


class Pipeline:
    def __init__(self, project_root, dataset_root):
        self.root = Path(project_root).resolve()
        self.raw = Path(dataset_root).resolve()
        self.folder = self.root/'data/manifests'
        self.config = read_json(self.root/'config/pipeline.json')
        self.summary = read_json(self.folder/'split_summary.json')
        self.pre = read_json(self.root/'results/preprocessing_config.json')
        require(self.summary['status'] == self.pre['status'] == 'PASSED', 'Prior phase not verified')
        require(self.config['seed'] == self.summary['seed'] == self.pre['seed'] == 42, 'Seed mismatch')
        require(self.pre['train_manifest_sha256'] == self.summary['manifest_sha256']['train'], 'Preprocessing uses different train manifest')
        require(digest(self.root/'src/preprocessing.py') == self.pre['preprocessing_source_sha256'], 'Preprocessing source changed')
        require(digest(self.folder/'class_mapping.json') == self.summary['class_mapping_sha256'], 'Class mapping hash mismatch')
        require(read_json(self.folder/'class_mapping.json') == CLASSES, 'Class mapping changed')
        require(self.pre['input_size'] == [224,224,3] and self.pre['output_dtype'] == 'uint8' and self.pre['output_range'] == [0,255], 'Preprocessing contract mismatch')
        require(self.config['normalization_location'] == 'model' and self.config['input_range'] == [0,255] and self.config['input_dtype'] == 'float32', 'Normalization contract mismatch')
        self.settings = HairSettings(**{k:v for k,v in self.pre['hair_removal'].items() if k != 'mode'})
        self._index = None

    def _paths(self, rows):
        """Use canonical relative paths, or resolve nested cloud release by filename + exact hash."""
        require(self.raw.is_dir(), f'Dataset root missing: {self.raw}')
        paths = []
        for r in rows:
            rel = Path(r['relative_path'])
            require(not rel.is_absolute() and '..' not in rel.parts and rel.name == r['image_id']+'.jpg', 'Invalid manifest path')
            direct = self.raw / rel
            if direct.is_file():
                choices = [direct]
            else:
                if self._index is None:
                    self._index = {}
                    for p in self.raw.rglob('*.jpg'):
                        self._index.setdefault(p.name, []).append(p)
                choices = self._index.get(rel.name, [])
            require(bool(choices), f'Missing image: {rel}')
            matches = [p for p in choices if digest(p) == r['file_sha256']]
            require(bool(matches), f'JPEG hash mismatch: {rel}')
            paths.append(str(sorted(matches)[0]))
        return paths

    def training_rows(self, split):
        require(split in ('train','val'), 'Training interface prohibits test data')
        return read_frozen_split(self.folder, split, self.summary)

    def training_dataset(self, split, mode='standard', batch_size=None, augment=True):
        rows = self.training_rows(split)
        return self._dataset(rows, mode, batch_size, shuffle=(split=='train'), augment=(split=='train' and augment))

    def final_test_dataset(self, *, final_selection_locked=False, mode='standard', batch_size=None):
        """Explicit evaluation-only interface; do not call before Phase 10 lock."""
        require(final_selection_locked is True, 'Test loader requires explicit final-selection lock acknowledgement')
        rows = read_frozen_split(self.folder, 'test', self.summary)
        return self._dataset(rows, mode, batch_size, shuffle=False, augment=False)

    def _dataset(self, rows, mode, batch_size, shuffle, augment):
        import tensorflow as tf
        require(mode in ('standard','hair_removal'), 'Unknown processing mode')
        cfg = self.config
        batch_size = cfg['batch_size'] if batch_size is None else batch_size
        require(batch_size in (cfg['batch_size'],cfg['fallback_batch_size']), 'Use fixed batch size 32 or documented fallback 16')
        paths = self._paths(rows)
        labels = np.array([int(r['label_id']) for r in rows],dtype=np.int32)
        ds = tf.data.Dataset.from_tensor_slices((paths,labels))
        if shuffle:
            ds = ds.shuffle(min(len(rows),cfg['shuffle_buffer']),seed=cfg['seed'],reshuffle_each_iteration=True)
        def decode(path):
            return load_processed(path.numpy().decode('utf-8'), mode, self.settings if mode=='hair_removal' else None).astype(np.float32)
        def load(path,label):
            image = tf.py_function(decode,[path],Tout=tf.float32)
            image = tf.ensure_shape(image,[224,224,3])
            return image,tf.ensure_shape(label,[])
        ds = ds.map(load,num_parallel_calls=cfg['parallel_calls'],deterministic=True).batch(batch_size,drop_remainder=False)
        if augment:
            layer = augmentation_layer(cfg)
            ds = ds.map(lambda x,y:(tf.clip_by_value(layer(x,training=True),0.,255.),y),num_parallel_calls=1,deterministic=True)
        options = tf.data.Options()
        options.experimental_deterministic = True
        options.threading.private_threadpool_size = max(2,cfg['parallel_calls'])
        return ds.with_options(options).prefetch(cfg['prefetch_batches'])


def augmentation_layer(cfg):
    import tensorflow as tf
    a = cfg['augmentation']; seed = cfg['seed']
    k = tf.keras.layers
    return tf.keras.Sequential([
        k.RandomFlip('horizontal_and_vertical',seed=seed),
        k.RandomRotation(a['rotation_degrees']/360,fill_mode=a['fill_mode'],interpolation=a['interpolation'],seed=seed+1),
        k.RandomZoom(a['zoom_fraction'],width_factor=a['zoom_fraction'],fill_mode=a['fill_mode'],interpolation=a['interpolation'],seed=seed+2),
        k.RandomTranslation(a['translation_fraction'],a['translation_fraction'],fill_mode=a['fill_mode'],interpolation=a['interpolation'],seed=seed+3),
    ],name='train_augmentation')


def model_normalization(architecture):
    """Attach exactly once at model input. EfficientNetB0 contains its own rescaling."""
    import tensorflow as tf
    if architecture == 'custom_cnn':
        return tf.keras.layers.Rescaling(1./255,name='input_rescale')
    if architecture == 'mobilenetv2':
        return tf.keras.layers.Rescaling(1./127.5,offset=-1.,name='input_rescale')
    if architecture == 'efficientnetb0':
        return tf.keras.layers.Activation('linear',name='raw_input_passthrough')
    raise ValueError('Unknown architecture')
