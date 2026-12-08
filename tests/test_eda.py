import pandas as pd
import pytest
from src.eda import summarize


def fixture():
    labels=['akiec','bcc','bkl','df','mel','nv','vasc']; mapping=dict(zip(labels,range(7)))
    rows=[dict(image_id=f'i{i}',lesion_id=f'l{i}',dx=c,age=50.,sex='unknown',localization='unknown',dx_type='histo') for i,c in enumerate(labels)]
    rows.append(dict(rows[-1],image_id='duplicate'))
    source=pd.DataFrame(rows); r=source.iloc[:7].copy(); r['group_id']=r.lesion_id; r['label_id']=r.dx.map(mapping); r['relative_path']=r.image_id+'.jpg'; r['file_sha256']=r.image_id; r['pixel_sha256']=r.image_id; r['width']=600; r['height']=450; r['channels']=3
    audit=dict(source_rows=8,retained_images=7,excluded_images=1,resolved_groups=7,retained_lesions=7,class_counts=dict.fromkeys(labels,1))
    return source,r,mapping,audit


def test_reconciles():
    s,r,m,a=fixture(); result=summarize(s,r,m,a); assert result['excluded_images']==1; assert result['singleton_groups']==7; assert result['original_class_counts']['vasc']==2


def test_rejects_duplicate_hash():
    s,r,m,a=fixture(); r.loc[1,'file_sha256']=r.loc[0,'file_sha256'];
    with pytest.raises(ValueError,match='Exact duplicates'): summarize(s,r,m,a)


def test_rejects_group_conflict():
    s,r,m,a=fixture(); r.loc[1,'group_id']=r.loc[0,'group_id'];
    with pytest.raises(ValueError,match='Invalid group'): summarize(s,r,m,a)


def test_rejects_count_mismatch():
    s,r,m,a=fixture(); a['retained_images']=8
    with pytest.raises(ValueError,match='totals'): summarize(s,r,m,a)


def test_figures(tmp_path):
    import cv2
    import numpy as np
    from src.eda import digest, make_figures
    s,r,m,a=fixture()
    for i,row in r.iterrows():
        path=tmp_path/row.relative_path
        assert cv2.imwrite(str(path),np.full((20,30,3),i*20,dtype=np.uint8))
        r.loc[i,'file_sha256']=digest(path)
    stats=summarize(s,r,m,a)
    names,chosen=make_figures(s,r,tmp_path,tmp_path/'figures',stats,42)
    assert len(names)==6 and len(chosen)==7
    assert all((tmp_path/'figures'/n).stat().st_size>0 for n in names)
