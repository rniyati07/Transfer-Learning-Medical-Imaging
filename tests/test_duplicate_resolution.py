from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.duplicate_resolution import resolve,review_pairs


def inventory(rows):
    return pd.DataFrame([dict(image_id=i,lesion_id=l,dx=d,file_sha256=h,pixel_sha256=h,relative_path=i+'.jpg',integrity_ok=True) for i,l,d,h in rows])


def review(df,a,b,decision='confirmed'):
    r=review_pairs(df,pd.DataFrame([dict(from_img=a+'.jpg',to_img=b+'.jpg',similarity=.98)]))
    r['decision']=decision
    r['notes']='fixture review'
    return r


def test_group_before_dedup_and_transitive():
    df=inventory([('A','L1','nv','h1'),('B','L2','nv','h1'),('C','L2','nv','h2'),('D','L3','nv','h3'),('E','L4','mel','h4')])
    kept,issues,s=resolve(df,review(df,'C','D'))
    assert set(kept.image_id)=={'A','C','D','E'}
    assert kept.loc[kept.dx=='nv','group_id'].nunique()==1
    assert s['exact_duplicate_exclusions']==1 and s['excluded_images']==1


def test_conflicts_quarantine_connected_groups():
    df=inventory([('A','L1','nv','h1'),('B','L1','nv','h2'),('C','L2','mel','h3'),('D','L3','df','h4')])
    kept,_,s=resolve(df,review(df,'A','C'))
    assert kept.image_id.tolist()==['D'] and s['quarantined_images']==3


def test_unresolved_quarantine():
    df=inventory([('A','L1','nv','h1'),('B','L2','nv','h2'),('C','L3','df','h3')])
    kept,_,s=resolve(df,review(df,'A','B','unresolved'))
    assert kept.image_id.tolist()==['C'] and s['unresolved_pairs']==1


def test_pending_blocks_finalize():
    df=inventory([('A','L1','nv','h1'),('B','L2','nv','h2')])
    with pytest.raises(ValueError): resolve(df,review(df,'A','B','pending'))


def test_unknown_reference_blocks():
    df=inventory([('A','L1','nv','h1')])
    with pytest.raises(ValueError): review(df,'A','B')


def test_exact_conflict():
    df=inventory([('A','L1','nv','h1'),('B','L2','mel','h1'),('C','L3','df','h2'),('D','L4','df','h3')])
    kept,_,s=resolve(df,review(df,'C','D'))
    assert set(kept.image_id)=={'C','D'} and s['quarantined_images']==2
