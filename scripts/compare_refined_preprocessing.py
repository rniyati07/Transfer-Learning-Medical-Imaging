"""Compare two preview configurations on identical training images."""
from pathlib import Path
import matplotlib.pyplot as plt
from preview_preprocessing import (ROOT, get_context, read_json, checked_image,
                                   inspect_image, HairSettings, require)


def main():
    raw, results, train, train_hash = get_context()
    original = read_json(results / 'preprocessing_history/candidate_A/candidate.json')
    a = read_json(results / 'preprocessing_history/candidate_B/candidate.json')
    b = read_json(results / 'preprocessing_stage/candidate.json')
    require(a['train_manifest_sha256'] == b['train_manifest_sha256'] == train_hash,
            'Training manifest mismatch')
    require({x['image_id'] for x in a['sampled']} == {x['image_id'] for x in b['sampled']},
            'Sample pools differ')
    require(a['settings'] != b['settings'], 'Candidates use identical settings')
    sa, sb = HairSettings(**a['settings']), HairSettings(**b['settings'])
    lookup = train.set_index('image_id', drop=False)
    rows = [r for r in original['review_records'] if r['coverage_rank'] == 'high' or
            (r['coverage_rank'] == 'middle' and r['dx'] == 'mel')]
    require(len(rows) == 8, 'Unexpected review rows')
    fig, axes = plt.subplots(len(rows), 5, figsize=(15, 3 * len(rows)),
                             squeeze=False, layout='constrained')
    for axrow, r in zip(axes, rows):
        row = lookup.loc[r['image_id']]
        require(row.file_sha256 == r['file_sha256'], 'Image hash mismatch')
        img = checked_image(raw, row)
        _, ma, _, ha = inspect_image(img, sa)
        _, mb, _, hb = inspect_image(img, sb)
        titles = (f"{r['dx'].upper()} {r['image_id']}\nOriginal",
                  f'B mask ({100*(ma>0).mean():.2f}%)', 'B output 224',
                  f'C mask ({100*(mb>0).mean():.2f}%)', 'C output 224')
        for ax, im, title in zip(axrow, (img, ma, ha, mb, hb), titles):
            ax.imshow(im, cmap='gray' if im.ndim == 2 else None,
                      vmin=0 if im.ndim == 2 else None,
                      vmax=255 if im.ndim == 2 else None)
            ax.set_title(title, fontsize=10)
            ax.axis('off')
    fig.suptitle(f'B: kernel {sa.kernel_size}, threshold {sa.threshold} | '
                 f'C: kernel {sb.kernel_size}, threshold {sb.threshold}, directional filter {sb.line_filter_length}', fontsize=13)
    out = results / 'figures/preprocessing_B_vs_C.png'
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f'Fixed-image comparison: {out}')


if __name__ == '__main__':
    main()
