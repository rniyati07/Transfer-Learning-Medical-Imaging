"""Phase 2D: read-only dataset exploration before any split or training."""
import json
from pathlib import Path
from hashlib import sha256

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def counts(series, labels):
    return {c: int((series == c).sum()) for c in labels}


def summarize(source, retained, class_mapping, audit):
    labels = list(sorted(class_mapping, key=class_mapping.get))
    required = {'image_id','lesion_id','dx','age','sex','localization','dx_type'}
    if not required <= set(source) or not required.union({'group_id','label_id','relative_path','file_sha256','pixel_sha256','width','height','channels'}) <= set(retained):
        raise ValueError('Missing required source or manifest fields')
    if source.image_id.duplicated().any() or retained.image_id.duplicated().any():
        raise ValueError('Duplicate image IDs')
    if len(source) != audit['source_rows'] or len(retained) != audit['retained_images'] or len(source)-len(retained) != audit['excluded_images']:
        raise ValueError('Audit totals do not reconcile')
    if not set(retained.image_id) <= set(source.image_id):
        raise ValueError('Unexpected retained IDs')
    if retained[['image_id','lesion_id','group_id','dx','file_sha256','pixel_sha256','relative_path']].isna().any().any():
        raise ValueError('Missing essential manifest fields')
    if not retained.label_id.eq(retained.dx.map(class_mapping)).all() or set(retained.dx) != set(labels):
        raise ValueError('Class mapping mismatch')
    if retained.groupby('group_id').dx.nunique().gt(1).any() or retained.groupby('lesion_id').group_id.nunique().gt(1).any():
        raise ValueError('Invalid group assignment')
    if retained.file_sha256.duplicated().any() or retained.pixel_sha256.duplicated().any():
        raise ValueError('Exact duplicates remain')
    if retained.group_id.nunique() != audit['resolved_groups'] or retained.lesion_id.nunique() != audit['retained_lesions']:
        raise ValueError('Group or lesion totals mismatch')
    orig = source.set_index('image_id').loc[retained.image_id]
    for col in ('lesion_id','dx','age','sex','localization','dx_type'):
        if not orig[col].reset_index(drop=True).equals(retained[col].reset_index(drop=True)):
            # Accept equivalent numeric dtypes (e.g. int vs float age).
            pd.testing.assert_series_equal(orig[col].reset_index(drop=True), retained[col].reset_index(drop=True), check_dtype=False)
    original_counts = counts(source.dx, labels)
    retained_counts = counts(retained.dx, labels)
    if retained_counts != audit['class_counts']:
        raise ValueError('Class counts differ from audit')
    group_counts = counts(retained.drop_duplicates('group_id').dx, labels)
    lesion_counts = counts(retained.drop_duplicates('lesion_id').dx, labels)
    sizes = retained.groupby('group_id').size()
    size_dist = {str(k):int(v) for k,v in sizes.value_counts().sort_index().items()}
    return dict(source_images=len(source), retained_images=len(retained), excluded_images=len(source)-len(retained),
                original_class_counts=original_counts, retained_class_counts=retained_counts,
                lesion_class_counts=lesion_counts, group_class_counts=group_counts,
                resolved_groups=int(sizes.size), original_lesion_ids=int(retained.lesion_id.nunique()),
                images_per_group_mean=float(sizes.mean()), max_group_size=int(sizes.max()),
                singleton_groups=int((sizes==1).sum()), multi_image_groups=int((sizes>1).sum()),
                group_size_distribution=size_dist, majority_to_minority_ratio=max(retained_counts.values())/min(retained_counts.values()),
                original_missing_values={c:int(source[c].isna().sum()) for c in sorted(required)},
                retained_missing_values={c:int(retained[c].isna().sum()) for c in sorted(required)},
                retained_metadata_distributions={c:{str(k):int(v) for k,v in retained[c].fillna('Missing').value_counts().items()} for c in ('sex','localization','dx_type')},
                age_summary={k:float(v) for k,v in retained.age.describe().items() if pd.notna(v)},
                image_dimensions={f'{w}x{h}':int(n) for (w,h),n in retained.groupby(['width','height']).size().items()})


def make_figures(source, retained, raw, figures, stats, seed):
    figures.mkdir(parents=True, exist_ok=True)
    names=[]
    def save(fig, name):
        fig.tight_layout(); fig.savefig(figures/name,dpi=150,bbox_inches='tight'); plt.close(fig); names.append(name)
    labels=list(stats['retained_class_counts'])
    x=np.arange(len(labels))
    fig,ax=plt.subplots(figsize=(9,5))
    bars=ax.bar(x,[stats['retained_class_counts'][c] for c in labels],color='#397b9d')
    ax.bar_label(bars,padding=3); ax.set_xticks(x,labels); ax.set_ylim(0,max(stats['retained_class_counts'].values())*1.12); ax.set_ylabel('Images'); ax.set_title('HAM10000 retained class distribution (pre-split)')
    save(fig,'eda_01_class_distribution.png')
    fig,ax=plt.subplots(figsize=(10,5))
    for offset,key,label,color in [(-.27,'retained_class_counts','Images','#397b9d'),(0,'lesion_class_counts','Original lesion IDs','#789db1'),(.27,'group_class_counts','Resolved groups','#c49b56')]:
        ax.bar(x+offset,[stats[key][c] for c in labels],width=.26,label=label,color=color)
    ax.set_xticks(x,labels); ax.set_ylabel('Count'); ax.set_title('Images, lesion IDs and resolved groups by class'); ax.legend()
    save(fig,'eda_02_group_distribution.png')
    fig,ax=plt.subplots(figsize=(8,4.5))
    gd=stats['group_size_distribution']; ax.bar(list(gd),list(gd.values()),color='#397b9d'); ax.set_yscale('log'); ax.set_xlabel('Images per resolved group'); ax.set_ylabel('Groups (log scale)'); ax.set_title('Resolved group sizes')
    save(fig,'eda_03_group_sizes.png')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    axes[0,0].hist(retained.age.dropna(),bins=range(0,101,5),color='#397b9d'); axes[0,0].set_xlabel('Age (years)'); axes[0,0].set_ylabel('Image records'); axes[0,0].set_title(f'Age (missing: {retained.age.isna().sum()})')
    for ax,col,title in zip([axes[0,1],axes[1,0],axes[1,1]],['sex','localization','dx_type'],['Recorded sex','Anatomical location','Diagnostic confirmation method']):
        s=retained[col].fillna('Missing').value_counts().sort_values(); ax.barh(s.index.astype(str),s.values,color='#397b9d'); ax.set_title(title); ax.set_xlabel('Image records')
    fig.suptitle('Retained metadata — image-level counts, not patient counts')
    save(fig,'eda_04_metadata.png')
    fig,axes=plt.subplots(2,4,figsize=(12,6)); chosen=[]
    for ax,c in zip(axes.flat,labels):
        row=retained.loc[retained.dx.eq(c)].sort_values('image_id').sample(1,random_state=seed).iloc[0]
        p=(raw/row.relative_path).resolve()
        if not p.is_relative_to(raw.resolve()) or digest(p)!=row.file_sha256: raise ValueError(f'Image path/hash mismatch: {row.image_id}')
        img=cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if img is None: raise ValueError(f'Unreadable image: {p}')
        ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); ax.set_title(f'{c} | {row.image_id}',fontsize=9); ax.axis('off'); chosen.append(str(row.image_id))
    for ax in list(axes.flat)[len(labels):]: ax.axis('off')
    fig.suptitle('Representative source images by recorded label (pre-split)')
    save(fig,'eda_05_class_examples.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    removed=stats['excluded_images']; axes[0].bar(['Original','Retained'],[len(source),len(retained)],color=['#789db1','#397b9d']); axes[0].set_ylim(0,len(source)*1.12)
    for b in axes[0].containers: axes[0].bar_label(b,padding=3)
    axes[0].set_ylabel('Images'); axes[0].set_title('Dataset retention')
    axes[1].bar(labels,[stats['original_class_counts'][c]-stats['retained_class_counts'][c] for c in labels],color='#c49b56'); axes[1].set_title(f'Excluded image records ({removed} total)'); axes[1].set_ylabel('Excluded images')
    save(fig,'eda_06_audit_reconciliation.png')
    return names,chosen
