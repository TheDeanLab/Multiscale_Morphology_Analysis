"""Sensitivity to the number of mitochondria sampled per pseudobulk."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import Figure4_unpaired_analysis as core

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=core.INPUT_DIR)
    p.add_argument('--out-dir', type=Path, default=core.OUTPUT_DIR)
    p.add_argument('--mapping', type=Path, default=None)
    p.add_argument('--repeats', type=int, default=1)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data, _ = core.load_inputs(args.data_dir, args.mapping or args.data_dir / 'Figure4_mouse_mapping_final(1).csv')
    rows = []
    for n in [10, 30, 60, 120]:
        for fold in range(3):
            test = {g: [data[g]['mice'][fold]] for g in core.GROUPS}
            train = {g: [m for m in data[g]['mice'] if m not in test[g]] for g in core.GROUPS}
            for rep in range(args.repeats):
                tr, te, model_seed = core.matched_draws(data, train, test, fold, rep, n_mito=n)
                for model in ['Mitochondria', 'Combined']:
                    pred, _, _ = core.train_evaluate(tr, te, model, model_seed)
                    from sklearn.metrics import f1_score
                    f1 = f1_score(te.Genotype, pred, labels=core.GROUPS, average='macro', zero_division=0)
                    rows.append({'MitochondriaPerPseudobulk': n, 'Fold': fold + 1, 'Repeat': rep + 1, 'Model': model, 'MacroF1': f1})
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / 'Supplement_pseudobulk_size_all.csv', index=False)
    summary = df.groupby(['MitochondriaPerPseudobulk', 'Model']).MacroF1.agg(Mean='mean', Min='min', Max='max').reset_index()
    summary.to_csv(args.out_dir / 'Supplement_pseudobulk_size_summary.csv', index=False)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for model, color in [('Combined', '#2C6388'), ('Mitochondria', '#9EC9B3')]:
        sub = summary[summary.Model == model]
        x = sub.MitochondriaPerPseudobulk.to_numpy()
        ax.plot(x, sub.Mean * 100, 'o-', color=color, label=model)
        ax.fill_between(x, sub.Min * 100, sub.Max * 100, color=color, alpha=0.14)
    ax.set_xticks([10, 30, 60, 120])
    ax.set_xlabel('Mitochondria sampled per pseudobulk')
    ax.set_ylabel('Mouse-held-out macro-F1 (%)')
    ax.set_ylim(0, 105)
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ['svg']:
        fig.savefig(args.out_dir / f'Supplement_pseudobulk_size.{ext}', dpi=350, bbox_inches='tight')
    plt.close(fig)
    print(summary.to_string(index=False))
if __name__ == '__main__':
    main()
