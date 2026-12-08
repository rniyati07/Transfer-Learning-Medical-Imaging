"""Create a Kaggle transfer archive with exact bytes, never the test manifest or raw data."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256

ROOT=Path(__file__).resolve().parents[1]
FILES=[
    'src/preprocessing.py','src/data_pipeline.py','src/models.py','src/training.py','src/evaluation.py',
    'scripts/train.py','tests/test_baseline.py','config/defaults.json','config/pipeline.json','config/training.json',
    'data/manifests/train.csv','data/manifests/val.csv','data/manifests/class_mapping.json','data/manifests/split_summary.json',
    'results/preprocessing_config.json','results/pipeline_smoke_local.json','results/pipeline_smoke_kaggle.json'
]

def main():
    for f in FILES:
        if not (ROOT/f).is_file(): raise FileNotFoundError(ROOT/f)
    dest=ROOT.parent/'phase6_project.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for f in FILES: z.write(ROOT/f,arcname=f)
    with ZipFile(dest) as z:
        assert z.testzip() is None and set(z.namelist())==set(FILES)
        for f in FILES:
            assert sha256(z.read(f)).digest()==sha256((ROOT/f).read_bytes()).digest(),f
    print(f'ZIP VERIFIED: {dest} ({len(FILES)} files)')

if __name__=='__main__':main()
