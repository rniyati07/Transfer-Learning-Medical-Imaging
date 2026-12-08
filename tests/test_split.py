from hashlib import sha256
import pandas as pd
import pytest
from src.split import (CLASSES, partition, validate_splits, verify_source_links,
                       summarize, csv_bytes, check_files)


def fixture():
    rows=[]
    for c,label in CLASSES.items():
        for g in range(40):
            for v in range(1+(g%3==0)):
                i=f'{c}_{g:02}_{v}'
                h=sha256(i.encode()).hexdigest()
                rows.append(dict(image_id=i,lesion_id=f'{c}_{g}',group_id=f'{c}_{g}',dx=c,
                                 label_id=str(label),relative_path=i+'.jpg',file_sha256=h,pixel_sha256=h))
    df=pd.DataFrame(rows)
    review=pd.DataFrame([dict(image_a='nv_00_0',image_b='nv_00_1',decision='confirmed')])
    return df,review


def test_stratified_complete_and_disjoint():
    df,review=fixture(); parts=partition(df); checks=validate_splits(df,parts,review)
    assert checks['complete_coverage'] and checks['published_pairs_checked']==1
    assert sum(len(p) for p in parts.values())==len(df)
    assert [p.group_id.nunique() for p in parts.values()]==[196,42,42]
    assert all(set(p.dx)==set(CLASSES) for p in parts.values())


def test_regeneration_independent_of_input_order():
    df,_=fixture(); a=partition(df); b=partition(df.sample(frac=1,random_state=9))
    assert all(csv_bytes(a[n])==csv_bytes(b[n]) for n in a)


def test_cross_partition_group_rejected():
    df,review=fixture(); parts=partition(df)
    multi=parts['train'].group_id.value_counts(); group=multi[multi>1].index[0]
    row=parts['train'][parts['train'].group_id==group].iloc[[0]]
    parts['train']=parts['train'].drop(row.index)
    parts['val']=pd.concat([parts['val'],row.assign(split='val')],ignore_index=True)
    with pytest.raises(ValueError,match='Leakage'): validate_splits(df,parts,review)


def test_missing_row_rejected():
    df,review=fixture(); parts=partition(df); parts['train']=parts['train'].iloc[1:]
    with pytest.raises(AssertionError): validate_splits(df,parts,review)


def test_published_link_rejected():
    df,_=fixture(); parts=partition(df)
    review=pd.DataFrame([dict(image_a=parts['train'].image_id.iloc[0],image_b=parts['test'].image_id.iloc[0],decision='confirmed')])
    with pytest.raises(ValueError,match='Published duplicate leakage'): validate_splits(df,parts,review)


def test_original_exact_exclusion_resolved():
    df,_=fixture(); extra=df.iloc[[0]].assign(image_id='excluded',relative_path='excluded.jpg')
    inv=pd.concat([df,extra],ignore_index=True)
    assert verify_source_links(df,inv)==1
    inv.loc[inv.image_id=='excluded','file_sha256']='0'*64
    inv.loc[inv.image_id=='excluded','pixel_sha256']='1'*64
    with pytest.raises(ValueError,match='Cannot resolve'): verify_source_links(df,inv)


def test_class_mapping_and_distribution():
    df,_=fixture(); stats,warnings=summarize(df,partition(df))
    assert not warnings
    assert sum(s['images'] for s in stats.values())==len(df)
    df.loc[0,'label_id']='99'
    with pytest.raises(ValueError,match='Class mapping'): partition(df)


def test_file_hash_verification(tmp_path):
    df,_=fixture(); df=df.iloc[[0]].copy(); path=tmp_path/df.relative_path.iloc[0]
    path.write_bytes(df.image_id.iloc[0].encode())
    assert check_files(df,tmp_path)==1
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Missing or changed'): check_files(df,tmp_path)
