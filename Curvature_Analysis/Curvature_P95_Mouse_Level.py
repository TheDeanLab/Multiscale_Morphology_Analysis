"""Mouse-level analysis of the 95th percentile of membrane curvature.

Each mouse is represented by the median P95 across its mapped hepatocytes.
Group comparisons use one-way ANOVA followed by Tukey's HSD test.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd


GROUPS = ('Normal', 'CTNNB1', 'NRAS')
COLORS = ('#999999', '#d77eaf', '#58a9d1')
CURVATURE_FILES = {
    'Normal': 'curvature_results_normal.xlsx',
    'CTNNB1': 'curvature_results_beta.xlsx',
    'NRAS': 'curvature_results_nras.xlsx',
}
MAPPING_FILES = {
    'Normal': 'Normal_withSampleID.xlsx',
    'CTNNB1': 'Beta_withSampleID.xlsx',
    'NRAS': 'Nras_withSampleID.xlsx',
}


def normalize_id(values):
    """Standardize cell identifiers to the cell_0000 format."""
    ids = values.astype(str).str.strip().str.extract(r'^cell_(\d+)$', expand=False)
    if ids.isna().any():
        raise ValueError(f'Unexpected cell IDs: {values[ids.isna()].tolist()}')
    return ids.astype(int).map(lambda n: f'cell_{n:04d}')


def load_cells(data_dir, output_dir, beta_sample_id=None):
    frames = []
    for genotype in GROUPS:
        cells = pd.read_excel(data_dir / CURVATURE_FILES[genotype])[['cell', 'p95']].copy()
        mapping = pd.read_excel(data_dir / MAPPING_FILES[genotype])[['CellID', 'SampleID']].copy()
        cells['CellID'] = normalize_id(cells['cell'])
        mapping['CellID'] = normalize_id(mapping['CellID'])

        # Optional assignment based on verified experimental records.
        if genotype == 'CTNNB1' and beta_sample_id is not None:
            if 'cell_0026' not in mapping.CellID.values:
                mapping.loc[len(mapping)] = ['cell_0026', beta_sample_id]

        cells = cells.merge(mapping, on='CellID', how='left', validate='one_to_one')
        cells['Genotype'] = genotype
        frames.append(cells)

    cells = pd.concat(frames, ignore_index=True)
    cells.to_csv(output_dir / 'Curvature_P95_cell_mapping.csv', index=False)
    missing = cells[cells.SampleID.isna()]
    missing_path = output_dir / 'Unmapped_cells.csv'
    if not missing.empty:
        missing.to_csv(missing_path, index=False)
        print(f'Warning: excluding {len(missing)} cells without mouse assignments.')
        cells = cells.dropna(subset=['SampleID']).copy()
    elif missing_path.exists():
        missing_path.unlink()

    cells['p95'] = pd.to_numeric(cells['p95'], errors='raise')
    if not np.isfinite(cells.p95).all():
        raise ValueError('Non-finite curvature values detected.')
    return cells


def significance_label(p):
    if p < 0.0001:
        return '****'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def analyze(cells, output_dir):
    mice = cells.groupby(['Genotype', 'SampleID'], as_index=False).agg(
        P95=('p95', 'median'), N_cells=('p95', 'size')
    )
    counts = mice.groupby('Genotype').size().reindex(GROUPS)
    if not (counts == 3).all():
        raise ValueError('Expected three independent mice per genotype.')

    arrays = [mice.loc[mice.Genotype == g, 'P95'].to_numpy() for g in GROUPS]
    f_stat, p_value = f_oneway(*arrays)
    tukey = pairwise_tukeyhsd(mice.P95, mice.Genotype)
    table = tukey.summary().data
    stats = pd.DataFrame(table[1:], columns=table[0])
    stats['p-adj'] = tukey.pvalues
    stats['meandiff'] = tukey.meandiffs
    stats[['lower', 'upper']] = tukey.confint
    stats['stars'] = stats['p-adj'].map(significance_label)

    mice.to_csv(output_dir / 'Curvature_P95_mouse_medians.csv', index=False)
    stats.to_csv(output_dir / 'Curvature_P95_Tukey.csv', index=False)
    pd.DataFrame({
        'F': [f_stat], 'p': [p_value], 'df_between': [2], 'df_within': [6]
    }).to_csv(output_dir / 'Curvature_P95_ANOVA.csv', index=False)
    print(mice.to_string(index=False))
    print(f'ANOVA F(2,6)={f_stat:.6g}, p={p_value:.8g}')
    print(stats.to_string(index=False))
    return arrays, stats


def plot_results(arrays, stats, output_dir):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 6,
        'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })
    fig, ax = plt.subplots(figsize=(2.0, 2.5))
    for i, (color, values) in enumerate(zip(COLORS, arrays)):
        ax.errorbar(
            i, values.mean(), yerr=values.std(ddof=1), fmt='_',
            markersize=15, color='black', elinewidth=1, capsize=3, zorder=4,
        )
        ax.scatter(
            i + np.linspace(-0.10, 0.10, len(values)), values,
            s=29, c=color, marker='D', edgecolors='black', linewidths=0.8, zorder=5,
        )

    lo = min(min(a.min(), a.mean() - a.std(ddof=1)) for a in arrays)
    hi = max(max(a.max(), a.mean() + a.std(ddof=1)) for a in arrays)
    step = 0.12 * max(hi - lo, 0.05)
    for k, (i, j) in enumerate(((0, 1), (1, 2), (0, 2))):
        g, h = GROUPS[i], GROUPS[j]
        match = ((stats.group1 == g) & (stats.group2 == h)) | (
            (stats.group1 == h) & (stats.group2 == g)
        )
        row = stats.loc[match].iloc[0]
        y = hi + step * (k + 1)
        tick = step * 0.23
        ax.plot([i, i, j, j], [y - tick, y, y, y - tick], color='black', lw=0.8)
        ax.text((i + j) / 2, y + step * 0.06, row['stars'],
                ha='center', va='bottom', fontsize=7)

    ax.set_ylim(lo - step * 0.6, hi + step * 3.9)
    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks(range(3), GROUPS)
    ax.set_ylabel(r'Median per-cell P95 curvature ($\mu$m$^{-1}$)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    fig.tight_layout(pad=0.7)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(output_dir / f'Curvature_P95_mouse_median.{ext}',
                    dpi=600, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--beta-cell-0026-sample-id', type=int, choices=(1, 2, 3),
                        help='Verified mouse ID for CTNNB1 cell_0026, if absent from mapping.')
    args = parser.parse_args()
    output_dir = args.out_dir or args.data_dir / 'Curvature_P95_mouse'
    output_dir.mkdir(parents=True, exist_ok=True)
    cells = load_cells(args.data_dir, output_dir, args.beta_cell_0026_sample_id)
    arrays, stats = analyze(cells, output_dir)
    plot_results(arrays, stats, output_dir)
    print(f'Results saved to: {output_dir.resolve()}')


if __name__ == '__main__':
    main()
