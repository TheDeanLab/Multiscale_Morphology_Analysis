"""Generate Figure 4C–E and supplementary plots from saved analysis tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / 'Figure4_unpaired_revision_results'
IMPORTANCE_CSV = RESULTS_DIR / 'Figure4E_importance_summary.csv'
OUTPUT_DIR = RESULTS_DIR / 'publication_figures'
PCA_FOLD_MAIN = 1
VALIDATED_COMPARISON_PVALUES = {}
GENOTYPES = ['Normal', 'CTNNB1', 'NRAS']
GENOTYPE_COLORS = {'Normal': '#999999', 'CTNNB1': '#EC8FC8', 'NRAS': '#3C9AC6'}
MODALITY_COLORS = {'Global': '#D8D8D8', 'Curvature': '#D8D8D8', 'Mitochondria': '#D8D8D8', 'Cell+Curvature': '#A9D1E3', 'Combined': '#2C6388'}
FEATURE_COLORS = {'Global': '#CDB69F', 'Curvature': '#BBA6D2', 'Mitochondria': '#9EC9B3'}
LABELS = {'Global': 'Cell', 'Curvature': 'Curvature', 'Mitochondria': 'Mito', 'Cell+Curvature': 'Cell +\nCurvature', 'Combined': 'All\ncombined'}

def setup():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.2, 'axes.labelsize': 10, 'axes.linewidth': 0.75, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def axes_style(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(direction='out', length=3, width=0.7)

def save(fig, name):
    fig.savefig(OUTPUT_DIR / f'{name}.svg', format='svg', bbox_inches='tight', facecolor='white')

def plot_c(ax, fold=1):
    f = RESULTS_DIR / f'Figure4C_fold{fold}_all_heldout_pseudobulks.csv'
    d = pd.read_csv(f)
    for g in GENOTYPES:
        q = d.loc[d.Genotype == g]
        ax.scatter(q.PC1, q.PC2, c=GENOTYPE_COLORS[g], s=24, alpha=0.88, edgecolors='none', label=g, zorder=3)
    variance_path = RESULTS_DIR / 'Figure4C_PCA_explained_variance.csv'
    if variance_path.exists():
        v = pd.read_csv(variance_path)
        row = v[v.Fold == fold]
        if not row.empty:
            ax.set_xlabel(f'PC1 ({float(row.iloc[0].PC1_percent):.1f}%)')
            ax.set_ylabel(f'PC2 ({float(row.iloc[0].PC2_percent):.1f}%)')
        else:
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
    else:
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
    ax.axhline(0, color='#E8E8E8', lw=0.55, zorder=0)
    ax.axvline(0, color='#E8E8E8', lw=0.55, zorder=0)
    axes_style(ax)
    ax.legend(frameon=False, fontsize=8, loc='best', handletextpad=0.2, labelspacing=0.3)
    return d

def plot_d(ax):
    df = pd.read_csv(RESULTS_DIR / 'biological_fold_summary.csv')
    order = ['Global', 'Curvature', 'Mitochondria', 'Cell+Curvature', 'Combined']
    order = [m for m in order if m in set(df.Modality)]
    if 'Cell+Curvature' not in order:
        print('NOTE: Cell+Curvature was not evaluated in this dataset; omitting this model.')
    for i, mod in enumerate(order):
        q = df[df.Modality == mod].sort_values('Fold')
        scores = q.MacroF1_mean.to_numpy() * 100
        x = i
        ax.bar(x, np.mean(scores), width=0.72, facecolor=MODALITY_COLORS[mod], edgecolor='#555555', linewidth=0.8, zorder=2)
        ax.errorbar(x, np.mean(scores), yerr=np.std(scores, ddof=1), fmt='none', ecolor='#555555', elinewidth=0.9, capsize=3, capthick=0.9, zorder=4)
        jitter = np.linspace(-0.11, 0.11, len(scores))
        ax.scatter(x + jitter, scores, s=28, color='#646464', alpha=0.9, edgecolor='white', linewidth=0.4, zorder=5)
        ax.text(x, 101.2, f'{np.mean(scores):.2f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(range(len(order)), [LABELS[m] for m in order])
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel('Macro F1 (%)')
    ax.set_xlim(-0.6, len(order) - 0.4)
    axes_style(ax)
    for (a, b), p in VALIDATED_COMPARISON_PVALUES.items():
        if a not in order or b not in order:
            continue
        i, j = (order.index(a), order.index(b))
        h = 105
        ax.plot([i, i, j, j], [h - 0.6, h, h, h - 0.6], color='#555555', lw=0.7, clip_on=False)
        mark = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        ax.text((i + j) / 2, h + 0.3, mark, ha='center', fontsize=9)
    return order

def pretty_feature(f):
    mod, name, stat = f.split('__')
    names = {'LongLength': 'Long length', 'SurfaceArea': 'Surface area', 'CompactNess': 'Compactness', 'p95': 'Curvature p95', 'median': 'Curvature median', 'Volume_um3': 'Mito volume', 'TotalSkeletonLength_um': 'Mito skeleton length', 'AvgDiameterFromVolume_um': 'Mito diameter', 'AspectRatio': 'Aspect ratio'}
    label = names.get(name, name)
    if stat == 'sd':
        label += ' SD'
    return label

def plot_e(ax):
    df = pd.read_csv(IMPORTANCE_CSV)
    omit = {'Mitochondria__TotalSkeletonLength_um__sd', 'Mitochondria__Volume_um3__sd'}
    df = df.loc[~df.Feature.isin(omit)].sort_values('MeanImportance', ascending=False).head(10)
    df = df.iloc[::-1]
    y = np.arange(len(df))
    ax.barh(y, df.MeanImportance.to_numpy(), height=0.74, color=[FEATURE_COLORS[f.split('__')[0]] for f in df.Feature], edgecolor='#666666', linewidth=0.55)
    ax.set_yticks(y, [pretty_feature(f) for f in df.Feature])
    ax.set_xlabel('Mean feature importance')
    ax.set_xlim(0, max(0.12, float((df.MeanImportance + df.get('FoldSDImportance', 0)).max()) * 1.12))
    ax.set_title('Top features driving the combined model', fontsize=10, weight='bold', pad=8)
    ax.legend(handles=[Patch(facecolor=FEATURE_COLORS[k], edgecolor='none', label=v) for k, v in [('Global', 'Global Feature'), ('Curvature', 'Curvature'), ('Mitochondria', 'Mitochondria')]], loc='lower right', frameon=False, fontsize=8)
    axes_style(ax)
    return df

def main():
    setup()
    fig, ax = plt.subplots(figsize=(3.65, 3.45))
    plot_c(ax, PCA_FOLD_MAIN)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.16, top=0.97)
    save(fig, 'Figure4C_original_style_main_fold')
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.35))
    for fold, ax in enumerate(axs, 1):
        plot_c(ax, fold)
        ax.set_title(f'Fold {fold}', fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.89, wspace=0.37)
    save(fig, 'Figure4C_supplement_all_folds')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.4, 3.35))
    plot_d(ax)
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.18, top=0.88)
    save(fig, 'Figure4D_original_style_mouse_heldout')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.65, 3.75))
    plot_e(ax)
    fig.subplots_adjust(left=0.32, right=0.98, bottom=0.15, top=0.89)
    save(fig, 'Figure4E_original_style_no_mito_SD')
    plt.close(fig)
    fig = plt.figure(figsize=(9.75, 6.8))
    gs = fig.add_gridspec(2, 2, left=0.08, right=0.97, bottom=0.09, top=0.95, width_ratios=[1, 1.15], height_ratios=[0.95, 1.05], wspace=0.47, hspace=0.5)
    ac = fig.add_subplot(gs[0, 0])
    plot_c(ac, PCA_FOLD_MAIN)
    ad = fig.add_subplot(gs[0, 1])
    plot_d(ad)
    ae = fig.add_subplot(gs[1, :])
    plot_e(ae)
    for ax, letter in [(ac, 'C'), (ad, 'D'), (ae, 'E')]:
        ax.text(-0.15, 1.05, letter, transform=ax.transAxes, fontsize=15, fontweight='bold', va='bottom')
    save(fig, 'Figure4_CDE_original_style_composite')
    plt.close(fig)
    df = pd.read_csv(RESULTS_DIR / 'biological_fold_summary.csv')
    order = ['Global', 'Curvature', 'Mitochondria', 'Cell+Curvature', 'Combined']
    heat = df.pivot(index='Modality', columns='Fold', values='MacroF1_mean').loc[order] * 100
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    im = ax.imshow(heat.values, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    ax.set_yticks(range(5), [LABELS[x].replace('\\n', ' ') for x in order])
    ax.set_xticks(range(3), ['Fold 1', 'Fold 2', 'Fold 3'])
    for i in range(5):
        for j in range(3):
            ax.text(j, i, f'{heat.iloc[i, j]:.2f}', ha='center', va='center', fontsize=9, color='white' if heat.iloc[i, j] > 72 else 'black')
    fig.colorbar(im, ax=ax, label='Macro F1 (%)', shrink=0.8)
    fig.tight_layout()
    save(fig, 'Supplement_Figure_fold_performance')
    plt.close(fig)
    importance = pd.read_csv(RESULTS_DIR / 'fold_feature_importance.csv')
    importance = importance[importance.Modality == 'Combined']
    omit = {'Mitochondria__TotalSkeletonLength_um__sd', 'Mitochondria__Volume_um3__sd'}
    imp = importance.groupby(['Feature', 'Fold'], as_index=False).Importance.mean()
    ranks = imp.groupby('Feature').Importance.mean().drop(index=list(omit), errors='ignore')
    top = ranks.nlargest(10).index
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for i, feature in enumerate(top[::-1]):
        d = imp[imp.Feature == feature].sort_values('Fold')
        vals = d.Importance.to_numpy()
        ax.barh(i, vals.mean(), height=0.72, color=FEATURE_COLORS[feature.split('__')[0]], edgecolor='#666666', linewidth=0.5)
        ax.scatter(vals, [i] * len(vals), s=17, color='#4d4d4d', zorder=4)
    ax.set_yticks(range(10), [pretty_feature(f) for f in top[::-1]])
    ax.set_xlabel('Impurity importance across training folds')
    axes_style(ax)
    fig.subplots_adjust(left=0.35, right=0.97, top=0.96, bottom=0.16)
    save(fig, 'Supplement_Figure_feature_importance_folds')
    plt.close(fig)
    print('Created editable-text SVG figures at', OUTPUT_DIR)
    print('Figure D: mean +/- SD across 3 held-out folds; descriptive scores.')
    print('Figure E: SD features hidden from display, not retrained or renormalized.')
if __name__ == '__main__':
    main()
