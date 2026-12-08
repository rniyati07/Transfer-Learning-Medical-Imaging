from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_audit import audit_integrity


def fixture(root, rows):
    pd.DataFrame(rows, columns=['image_id','lesion_id','dx']).to_csv(root/'HAM10000_metadata.csv', index=False)


def image(root, name, value=100):
    assert cv2.imwrite(str(root / (name + '.jpg')), np.full((12, 16, 3), value, np.uint8))


def test_clean(tmp_path):
    fixture(tmp_path, [('A','L1','nv'),('B','L2','mel')])
    image(tmp_path, 'A'); image(tmp_path, 'B', 200)
    rows, issues, summary = audit_integrity(tmp_path)
    assert rows.integrity_ok.all() and issues.empty
    assert summary['integrity_ok_rows'] == 2 and summary['final_retained_count'] is None
    assert rows.width.tolist() == [16,16]


def test_duplicate_content(tmp_path):
    fixture(tmp_path, [('A','L1','nv'),('B','L2','nv')])
    image(tmp_path, 'A'); (tmp_path/'B.jpg').write_bytes((tmp_path/'A.jpg').read_bytes())
    rows, issues, summary = audit_integrity(tmp_path)
    assert len(rows) == 2 and rows.integrity_ok.all()
    assert summary['duplicate_hash_group_counts'] == {'file_sha256':1, 'pixel_sha256':1}
    assert summary['status'] == 'REVIEW_REQUIRED'


def test_invalid_missing_conflicting(tmp_path):
    fixture(tmp_path, [('A','L1','nv'),('B','L1','mel'),('C','L3','df'),('D','L4','bad')])
    image(tmp_path, 'A'); (tmp_path/'B.jpg').write_bytes(b'broken'); image(tmp_path, 'D'); image(tmp_path,'extra')
    rows, issues, summary = audit_integrity(tmp_path)
    assert summary['flagged_rows'] == 4
    assert {'lesion_label_conflict','invalid_image','missing_image','missing_or_invalid_required_field','extra_image'} <= set(issues.issue_type)
    assert summary['readable_rgb_images'] == 3


def test_ambiguous_paths_and_metadata_ids(tmp_path):
    fixture(tmp_path, [('A','L1','nv'),('A','L1','nv')])
    image(tmp_path,'A'); (tmp_path/'nested').mkdir(); image(tmp_path/'nested','A',200)
    rows, issues, summary = audit_integrity(tmp_path)
    assert summary['flagged_rows'] == 2
    assert {'duplicate_metadata_id','ambiguous_image_path','multiple_image_paths'} <= set(issues.issue_type)
