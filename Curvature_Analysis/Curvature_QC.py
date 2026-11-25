#!/usr/bin/env python3
"""Curvature quality control and size-normalized curvature analysis.

PCA is fitted to all cells. CTNNB1 cell_0044 is omitted only from
 the PCA display. Cell-level tests and HC3 regression are exploratory
 because they do not account for clustering within mice.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from scipy.stats import linregress, kruskal, mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

def generate_qc_plots(D, BASE):
    """Generate QC panels and export the cell-level audit."""
    ORDER = ['Normal', 'CTNNB1', 'NRAS']
    COL = {'Normal': '#777777', 'CTNNB1': '#c878aa', 'NRAS': '#2877a5'}
    MARK = {'Normal': 'o', 'CTNNB1': 's', 'NRAS': '^'}
    PINK = '#c878aa'
    BLUE = '#2877a5'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#666666', 'axes.linewidth': 0.85, 'svg.fonttype': 'none'})

    def style(ax):
        ax.set_facecolor('#d3d3d3')
        ax.grid(True, color='#bcbcbc', linewidth=0.65, alpha=0.8)
        ax.set_axisbelow(True)

    def save(fig, name):
        for ext in ('svg', 'png', 'pdf'):
            fig.savefig(BASE / (name + '.' + ext), bbox_inches='tight', dpi=320)
        plt.close(fig)
    features = ['Sphericity', 'Solidity', 'AspectRatio', 'Roughness', 'CompactNess']
    pca = PCA(n_components=2)
    xy = pca.fit_transform(StandardScaler().fit_transform(D[features]))
    D['PC1'] = xy[:, 0]
    D['PC2'] = xy[:, 1]
    D['PCA_displayed'] = ~((D.Group == 'CTNNB1') & (D.CellName == 'cell_0044'))
    D['Size_normalized_H95'] = D.P95Abs * np.cbrt(D.Volume_um3)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    style(ax)
    for g in ORDER:
        for inc in (0, 1):
            s = D[(D.Group == g) & (D.Included == inc) & D.PCA_displayed]
            ax.scatter(s.PC1, s.PC2, marker=MARK[g], s=42, facecolor=COL[g] if inc else 'none', edgecolor=COL[g], alpha=0.85, linewidth=0.95, zorder=3)
            if len(s) >= 3:
                xy = s[['PC1', 'PC2']].to_numpy()
                h = ConvexHull(xy)
                idx = np.r_[h.vertices, h.vertices[0]]
                ax.plot(xy[idx, 0], xy[idx, 1], color=COL[g], ls='--' if inc else ':', lw=1.15, alpha=0.8)
    handles = [Line2D([], [], marker=MARK[g], ls='none', markerfacecolor=COL[g], markeredgecolor='#444', label=g, markersize=7) for g in ORDER]
    handles += [Line2D([], [], marker='o', ls='none', markerfacecolor='#888', markeredgecolor='#444', label='Included (filled)', markersize=7), Line2D([], [], marker='o', ls='none', markerfacecolor='none', markeredgecolor='#444', label='Excluded (open)', markersize=7)]
    ax.legend(handles=handles, fontsize=8, frameon=True, loc='best')
    ax.set_xlabel(f'PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)')
    ax.set_ylabel(f'PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)')
    ax.set_title('A  Global morphology: curvature inclusion', loc='left', fontweight='bold')
    fig.text(0.13, 0.015, 'CTNNB1 cell_0044 omitted from visualization only; PCA fitted on all 141 cells.', fontsize=8, color='#444')
    save(fig, 'QC_A_PCA')
    S = D[(D.Included == 1) & D.Volume_um3.gt(0) & D.P95Abs.gt(0)].copy()
    S['logV'] = np.log(S.Volume_um3)
    S['logH'] = np.log(S.P95Abs)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    style(ax)
    for g in ORDER:
        s = S[S.Group == g]
        ax.scatter(s.Volume_um3, s.P95Abs, c=COL[g], marker=MARK[g], s=45, edgecolors='#444', linewidth=0.35, alpha=0.83, label=f'{g} (n={len(s)})')
        r = linregress(np.log(s.Volume_um3), np.log(s.P95Abs))
        xx = np.geomspace(s.Volume_um3.min(), s.Volume_um3.max(), 100)
        ax.plot(xx, np.exp(r.intercept + r.slope * np.log(xx)), color=COL[g], lw=1.7)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Cell volume (µm³)')
    ax.set_ylabel('95th percentile absolute mean curvature (µm⁻¹)')
    ax.set_title('B  Curvature versus cell volume', loc='left', fontweight='bold')
    ax.legend(frameon=True, fontsize=9)
    save(fig, 'QC_B_Volume_Curvature')
    fig, ax = plt.subplots(figsize=(6.5, 5.4))
    style(ax)
    rng = np.random.default_rng(123)
    for i, g in enumerate(ORDER):
        s = S[S.Group == g]
        vals = s.Size_normalized_H95.to_numpy()
        ax.boxplot([vals], positions=[i], widths=0.46, showfliers=False, patch_artist=True, boxprops={'facecolor': COL[g], 'alpha': 0.24, 'edgecolor': COL[g]}, medianprops={'color': '#222', 'linewidth': 1.7}, whiskerprops={'color': COL[g]}, capprops={'color': COL[g]})
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(vals)), vals, marker=MARK[g], s=34, c=COL[g], edgecolor='#444', linewidth=0.3, zorder=3)
    ax.set_xticks(range(3), [f'{g}\n(n={len(S[S.Group == g])})' for g in ORDER])
    ax.set_ylabel('Size-normalized curvature (H₉₅ × V¹ᐟ³)')
    ax.set_title('C  Geometric scale-normalized curvature', loc='left', fontweight='bold')
    save(fig, 'QC_C_Normalized_Curvature')
    model = smf.ols('logH ~ C(Group, Treatment(reference="Normal")) + logV', data=S).fit(cov_type='HC3')
    ci = model.conf_int()
    terms = [t for t in model.params.index if 'C(Group' in t]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    style(ax)
    for i, t in enumerate(terms):
        g = 'CTNNB1' if 'CTNNB1' in t else 'NRAS'
        v = np.exp(model.params[t])
        lo, hi = np.exp(ci.loc[t])
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt=MARK[g], color=COL[g], ms=9, capsize=4, lw=2)
    ax.axvline(1, ls='--', color='#555')
    ax.set_yticks(range(len(terms)), ['CTNNB1 vs Normal', 'NRAS vs Normal'])
    ax.set_ylim(-0.65, len(terms) - 0.35)
    ax.invert_yaxis()
    ax.set_xlabel('Volume-adjusted curvature ratio (95% CI)')
    ax.set_title('D  Volume-adjusted genotype effects', loc='left', fontweight='bold')
    fig.text(0.13, 0.015, 'Exploratory OLS (HC3); mouse-level clustering not accounted for.', fontsize=8, color='#444')
    save(fig, 'QC_D_Adjusted_Curvature')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7))
    for j, pc in enumerate(('PC1', 'PC2')):
        ax = axes[j]
        style(ax)
        for i, g in enumerate(ORDER):
            for k, inc in enumerate((1, 0)):
                v = D[(D.Group == g) & (D.Included == inc)][pc].to_numpy()
                x = i + (-0.16 if inc else 0.16)
                ax.scatter(x + rng.normal(0, 0.045, len(v)), v, s=22, marker=MARK[g], c=PINK if inc else BLUE, edgecolor='#555', linewidth=0.25, alpha=0.8)
                ax.plot([x - 0.08, x + 0.08], [np.median(v)] * 2, color='#222', lw=2)
        ax.set_xticks(range(3), ORDER)
        ax.set_ylabel(pc + ' score')
        ax.set_title(pc + ' by curvature inclusion')
    fig.legend(handles=[Line2D([], [], marker='o', ls='none', color=PINK, label='Included'), Line2D([], [], marker='o', ls='none', color=BLUE, label='Excluded')], loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.025))
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    save(fig, 'QC_E_PC_Scores')
    with pd.ExcelWriter(BASE / 'Curvature_QC_Publication_Data.xlsx', engine='openpyxl') as writer:
        for name, frame in [('All_Cells', D), ('Excluded_Cells', D[D.Included == 0]), ('Curvature_Included', D[D.Included == 1]), ('PCA_Displayed', D[D.PCA_displayed]), ('Outlier_Audit', D[~D.PCA_displayed])]:
            frame.to_excel(writer, sheet_name=name, index=False)
        pd.DataFrame({'Item': ['PCA', 'Outlier', 'Curvature', 'Volume', 'Regression', 'Included'], 'Description': ['Standardized five-feature PCA fitted to all cells', 'CTNNB1 cell_0044 omitted from PCA display only', 'P95 of absolute mean curvature', 'Verify physical voxel calibration (0.17 µm)', 'Exploratory HC3 OLS; not mouse-cluster adjusted', '1 = included; 0 = excluded']}).to_excel(writer, sheet_name='Readme', index=False)


def normalized_curvature_statistics(D, BASE):
    """Generate the annotated normalized-curvature panel and test tables."""
    D = D.copy()
    D = D[(D.Included == 1) & D.P95Abs.gt(0) & D.Volume_um3.gt(0)].copy()
    D['Normalized_curvature'] = D.P95Abs * np.cbrt(D.Volume_um3)
    order = ['Normal', 'CTNNB1', 'NRAS']
    colors = {'Normal': '#777777', 'CTNNB1': '#c878aa', 'NRAS': '#2877a5'}
    markers = {'Normal': 'o', 'CTNNB1': 's', 'NRAS': '^'}
    vals = [D.loc[D.Group == g, 'Normalized_curvature'].to_numpy() for g in order]
    H, pglobal = kruskal(*vals)
    pairs = [('Normal', 'CTNNB1'), ('Normal', 'NRAS'), ('CTNNB1', 'NRAS')]
    rows = []
    for a, b in pairs:
        x = D.loc[D.Group == a, 'Normalized_curvature'].to_numpy()
        y = D.loc[D.Group == b, 'Normalized_curvature'].to_numpy()
        u, p = mannwhitneyu(x, y, alternative='two-sided', method='auto')
        rows.append([a, b, len(x), len(y), float(np.median(x)), float(np.median(y)), float(u), float(p)])
    adj = multipletests([r[-1] for r in rows], method='holm')[1]
    for r, q in zip(rows, adj):
        r.extend([float(q), '***' if q < 0.001 else '**' if q < 0.01 else '*' if q < 0.05 else 'ns'])
    print('Kruskal Wallis', H, pglobal)
    print(*rows, sep='\n')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none', 'axes.edgecolor': '#666666'})
    fig, ax = plt.subplots(figsize=(7, 6.3))
    ax.set_facecolor('#d3d3d3')
    ax.grid(True, color='#bcbcbc', alpha=0.8)
    ax.set_axisbelow(True)
    rng = np.random.default_rng(123)
    for i, g in enumerate(order):
        v = vals[i]
        c = colors[g]
        ax.boxplot([v], positions=[i], widths=0.45, showfliers=False, patch_artist=True, boxprops={'facecolor': c, 'alpha': 0.24, 'edgecolor': c}, medianprops={'color': '#222', 'linewidth': 1.7}, whiskerprops={'color': c}, capprops={'color': c})
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, marker=markers[g], s=36, c=c, edgecolor='#444', linewidth=0.3, zorder=3)
    maxv = max(map(np.max, vals))
    minv = min(map(np.min, vals))
    span = maxv - minv
    step = 0.095 * span
    for j, (a, b, *rest) in enumerate(rows):
        q = rest[-2]
        star = rest[-1]
        x1 = order.index(a)
        x2 = order.index(b)
        y = maxv + step * (j + 0.45)
        ax.plot([x1, x1, x2, x2], [y - step * 0.13, y, y, y - step * 0.13], color='#333', lw=1)
        ax.text((x1 + x2) / 2, y + step * 0.08, star, ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.set_ylim(min(0, minv - 0.08 * span), maxv + step * 4.2)
    ax.set_xticks(range(3), [f'{g}\n(n={len(v)})' for g, v in zip(order, vals)])
    ax.set_ylabel('Size-normalized curvature (H₉₅ × V¹ᐟ³)')
    ax.set_title('Geometric scale-normalized curvature', loc='left', fontweight='bold')
    fig.text(0.13, 0.015, 'Kruskal–Wallis; pairwise Mann–Whitney U, Holm adjusted. Cell-level exploratory tests.', fontsize=8, color='#444')
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    for ext in ('svg', 'png', 'pdf'):
        fig.savefig(BASE / f'QC_C_Normalized_Curvature_Statistics.{ext}', bbox_inches='tight', dpi=320)
    plt.close(fig)
    columns = ['Group A', 'Group B', 'n A', 'n B', 'Median A', 'Median B', 'Mann-Whitney U', 'Raw p', 'Holm-adjusted p', 'Significance']
    pairwise = pd.DataFrame(rows, columns=columns)
    omnibus = pd.DataFrame({'Analysis': ['Three-group comparison'], 'Kruskal–Wallis H': [H], 'Omnibus p-value': [pglobal]})
    pairwise.to_csv(BASE / 'Normalized_Curvature_Pairwise.csv', index=False)
    omnibus.to_csv(BASE / 'Normalized_Curvature_Omnibus.csv', index=False)
    with pd.ExcelWriter(BASE / 'Curvature_QC_Publication_Data_With_Statistics.xlsx', engine='openpyxl') as writer:
        for name, frame in pd.read_excel(BASE / 'Curvature_QC_Publication_Data.xlsx', sheet_name=None).items():
            frame.to_excel(writer, sheet_name=name, index=False)
        omnibus.to_excel(writer, sheet_name='Normalized_Curvature_Stats', index=False)
        pairwise.to_excel(writer, sheet_name='Normalized_Curvature_Stats', startrow=3, index=False)
        pd.DataFrame({'Field': ['Definition', 'Omnibus', 'Post hoc', 'Caution'], 'Description': ['P95 × cell volume^(1/3)', 'Kruskal–Wallis', 'Two-sided Mann–Whitney U with Holm correction', 'Exploratory cell-level tests; mouse clustering not accounted for']}).to_excel(writer, sheet_name='Statistics_Notes', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out-dir', type=Path)
    args = parser.parse_args()
    output = args.out_dir or args.data_dir
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data_dir / 'Curvature_QC_Analysis_Data.csv')
    generate_qc_plots(data.copy(), output)
    normalized_curvature_statistics(data, output)
    print(f'Results saved to {output.resolve()}')


if __name__ == '__main__':
    main()
