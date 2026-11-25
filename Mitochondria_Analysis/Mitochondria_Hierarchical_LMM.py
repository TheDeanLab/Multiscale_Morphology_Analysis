"""Hierarchical analysis of mitochondrial morphology.

Fit log-scale random-intercept models and export mouse-level sensitivity
analyses, mitochondrial distributions, and supplementary statistical tables.
"""
from pathlib import Path
from itertools import combinations
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm, ttest_ind
from statsmodels.formula.api import mixedlm
from statsmodels.stats.multitest import multipletests
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
FEATURE = 'AvgDiameterFromVolume_um'
FEATURES_FOR_TABLE = ['AvgDiameterFromVolume_um', 'Volume_um3', 'MajorAxisLength_um', 'TotalSkeletonLength_um', 'backbone_length_um']
CELL_ID_COL = 'ImageName'
# ImageName may substitute for mouse ID only when each cell is from a distinct mouse.
MOUSE_ID_COL = None
LEFT_GROUP, RIGHT_GROUP = ('Normal', 'NRAS')
AGGREGATION = 'median'
# Welch two-sided t-test on mouse-level medians; plot P values are unadjusted.
TTEST_EQUAL_VAR = False
SHOW_NUMERIC_P = True
PLOT_MITO_DOTS = False
MAX_MITO_DOTS = 400
GROUPS = {'Normal': {'file': 'normal_corrected_Exm.xlsx', 'color': '#7f7f7f', 'dark': '#4d4d4d'}, 'CTNNB1': {'file': 'beta_corrected_Exm.xlsx', 'color': '#e377c2', 'dark': '#c44e9b'}, 'NRAS': {'file': 'Nras_corrected_original_scale_volume_divided_by_16.xlsx', 'color': '#1f77b4', 'dark': '#0f4c81'}, 'PPC': {'file': 'PPC_corrected_ExM.xlsx', 'color': '#D8B4F8', 'dark': '#7b3fcf'}, 'PCC': {'file': 'PCC_corrected_ExM.xlsx', 'color': '#ADD8E6', 'dark': '#1f77b4'}}
OUTPUT_DIR = Path('results')
LABELS = {'AvgDiameterFromVolume_um': 'Mitochondrial diameter (µm)', 'Volume_um3': 'Mitochondrial volume (µm³)', 'MajorAxisLength_um': 'Major axis length (µm)', 'TotalSkeletonLength_um': 'Skeleton length (µm)', 'backbone_length_um': 'Backbone length (µm)'}
SELECTED = [LEFT_GROUP, RIGHT_GROUP]

def load():
    chunks = []
    for g in SELECTED:
        f = Path(GROUPS[g]['file'])
        if not f.is_file():
            raise FileNotFoundError(f'{g}: {f}')
        d = pd.read_excel(f)
        if CELL_ID_COL not in d:
            raise KeyError(f'{CELL_ID_COL} missing in {f}')
        if d[CELL_ID_COL].isna().any():
            raise ValueError(f'Missing cell IDs in {g}')
        d['Group'] = g
        d['Cell_ID'] = g + '::' + d[CELL_ID_COL].astype(str)
        if MOUSE_ID_COL is None:
            d['Cluster_ID'] = d['Cell_ID']
        else:
            if MOUSE_ID_COL not in d.columns or d[MOUSE_ID_COL].isna().any():
                raise ValueError(f'{g}: missing valid mouse ID column {MOUSE_ID_COL}')
            d['Cluster_ID'] = g + '::' + d[MOUSE_ID_COL].astype(str)
        print(f'{g}: {len(d)} mitochondria, {d.Cell_ID.nunique()} cells, {d.Cluster_ID.nunique()} mice')
        chunks.append(d)
    return pd.concat(chunks, ignore_index=True)

def clean(df, feature):
    if feature not in df:
        raise KeyError(f'Missing feature {feature}')
    d = df[['Group', 'Cell_ID', 'Cluster_ID', feature]].copy()
    d[feature] = pd.to_numeric(d[feature], errors='coerce')
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=[feature])

def mouse_summaries(d, feature):
    return d.groupby(['Group', 'Cluster_ID'], as_index=False)[feature].agg(AGGREGATION)

def exact_p(c, feature):
    a = c.loc[c.Group == LEFT_GROUP, feature].to_numpy(float)
    b = c.loc[c.Group == RIGHT_GROUP, feature].to_numpy(float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    pooled = np.r_[a, b]
    n = len(a)
    obs = abs(a.mean() - b.mean())
    extreme = 0
    total = 0
    for ix in combinations(range(len(pooled)), n):
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(ix)] = True
        stat = abs(pooled[mask].mean() - pooled[~mask].mean())
        extreme += stat >= obs - 1e-12
        total += 1
    return extreme / total

def mouse_ttest(c, feature):
    """Two-sided unpaired t-test of one summary per independent mouse."""
    a = c.loc[c.Group == LEFT_GROUP, feature].to_numpy(dtype=float)
    b = c.loc[c.Group == RIGHT_GROUP, feature].to_numpy(dtype=float)
    if len(a) < 2 or len(b) < 2:
        return (np.nan, np.nan)
    res = ttest_ind(a, b, equal_var=TTEST_EQUAL_VAR, alternative='two-sided')
    return (float(res.statistic), float(res.pvalue))

def p_stars(p):
    if not np.isfinite(p):
        return 'NA'
    if p < 0.0001:
        return '****'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'

def annotate_ttest(ax, p, data_values):
    """Bracket and unadjusted mouse-level t-test stars above both groups."""
    values = np.asarray(data_values, dtype=float)
    lo, hi = (float(np.min(values)), float(np.max(values)))
    span = max(hi - lo, abs(hi) * 0.1, 1e-06)
    y = hi + 0.13 * span
    h = 0.05 * span
    ax.plot([0, 0, 1, 1], [y, y + h, y + h, y], lw=1.1, c='black', clip_on=False)
    ax.text(0.5, y + h + 0.045 * span, p_stars(p), ha='center', va='bottom', fontsize=11)
    if SHOW_NUMERIC_P:
        ax.text(0.5, y + h + 0.2 * span, f'P = {p:.3g}', ha='center', va='bottom', fontsize=8)
        ax.set_ylim(top=hi + 0.5 * span)
    else:
        ax.set_ylim(top=hi + 0.32 * span)
    if lo >= 0:
        ax.set_ylim(bottom=max(0, lo - 0.15 * span))

def plot(df, feature):
    d = clean(df, feature)
    c = mouse_summaries(d, feature)
    if any((d.loc[d.Group == g, feature].empty for g in SELECTED)):
        raise ValueError(f'No valid observations for {feature} in one or both groups')
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(2.5, 3.2))
    vals = [d.loc[d.Group == g, feature].to_numpy() for g in SELECTED]
    v = ax.violinplot(vals, positions=[0, 1], widths=0.65, showmedians=True, showextrema=False)
    for body, g in zip(v['bodies'], SELECTED):
        body.set_facecolor(GROUPS[g]['color'])
        body.set_edgecolor(GROUPS[g]['dark'])
        body.set_alpha(0.55)
    v['cmedians'].set_color('#333333')
    if PLOT_MITO_DOTS:
        for i, x in enumerate(vals):
            x = rng.choice(x, size=min(MAX_MITO_DOTS, len(x)), replace=False)
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(x)), x, s=2, alpha=0.15, color=GROUPS[SELECTED[i]]['dark'], rasterized=True)
    finish(ax, feature, False)
    save(fig, f'Main_{feature}_{LEFT_GROUP}_vs_{RIGHT_GROUP}')
    fig, ax = plt.subplots(figsize=(2.2, 3))
    for i, g in enumerate(SELECTED):
        x = c.loc[c.Group == g, feature].to_numpy()
        color = GROUPS[g]['color']
        dark = GROUPS[g]['dark']
        ax.boxplot(x, positions=[i], widths=0.42, patch_artist=True, showfliers=False, boxprops=dict(facecolor=color, edgecolor=dark, alpha=0.55), medianprops=dict(color=dark, linewidth=1.5), whiskerprops=dict(color='#555555'), capprops=dict(color='#555555'))
        ax.scatter(i + rng.uniform(-0.065, 0.065, len(x)), x, s=26, color=dark, zorder=5)
    _, t_p = mouse_ttest(c, feature)
    annotate_ttest(ax, t_p, c[feature].to_numpy())
    finish(ax, feature, True)
    save(fig, f'Supp_mouse_{feature}_{LEFT_GROUP}_vs_{RIGHT_GROUP}')
    c.to_csv(OUTPUT_DIR / f'Mouse_summaries_{feature}_{LEFT_GROUP}_vs_{RIGHT_GROUP}.csv', index=False)

def finish(ax, feature, per_mouse):
    ax.set_xticks([0, 1], ['PP' if g == 'PPC' else 'PC' if g == 'PCC' else g for g in SELECTED])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(LABELS.get(feature, feature))
    if per_mouse:
        ax.set_ylabel('Per-mouse ' + AGGREGATION + ' ' + LABELS.get(feature, feature))
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=9)

def save(fig, stem):
    fig.tight_layout()
    for ext in ['svg', 'png']:
        fig.savefig(OUTPUT_DIR / f'{stem}.{ext}', dpi=600, bbox_inches='tight')
    plt.close(fig)



def stable_lmm(d, feature):
    """Log-scale random-intercept LMM; asymptotic uncertainty, not small-sample corrected."""
    if (d[feature] <= 0).any():
        return {'LMM_status': 'SKIPPED: nonpositive observations; log LMM not suitable'}
    d = d.copy()
    d['log_y'] = np.log(d[feature])
    d['Group'] = pd.Categorical(d['Group'], categories=[RIGHT_GROUP, LEFT_GROUP])
    term = f'C(Group)[T.{LEFT_GROUP}]'
    n_mice = d['Cluster_ID'].nunique()
    if n_mice < 4 or d.groupby('Group', observed=True)['Cluster_ID'].nunique().min() < 2:
        return {'LMM_status': 'SKIPPED: fewer than two independent mice per group'}
    model = mixedlm('log_y ~ C(Group)', data=d, groups=d['Cluster_ID'])
    candidates = []
    failures = []
    for method in ('bfgs', 'lbfgs', 'powell'):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fit = model.fit(reml=True, method=method, maxiter=3000, disp=False)
            beta = float(fit.fe_params[term])
            se = float(fit.bse_fe[term])
            rv = float(fit.cov_re.iloc[0, 0])
            resid = float(fit.scale)
            if fit.converged and np.isfinite(fit.llf) and np.isfinite(beta) and np.isfinite(se) and (se > 0) and np.isfinite(rv) and (rv >= 0) and np.isfinite(resid) and (resid > 0):
                candidates.append((float(fit.llf), method, fit, beta, se, rv, resid, '; '.join((str(w.message) for w in caught))))
            else:
                failures.append(f'{method}: nonconverged or invalid estimates')
        except Exception as exc:
            failures.append(f'{method}: {exc}')
    if not candidates:
        return {'LMM_status': 'FAILED; do not report estimates. ' + ' | '.join(failures)}
    llf, method, fit, beta, se, rv, resid, warn = max(candidates, key=lambda item: item[0])
    llfs = [item[0] for item in candidates]
    optimizer_disagreement = max(llfs) - min(llfs) > 0.001
    boundary = rv < 1e-08
    status = 'Converged'
    if boundary:
        status += '; random-intercept variance near boundary'
    if optimizer_disagreement:
        status += '; WARNING: optimizers disagree on log-likelihood'
    return {'LMM_log_effect': beta, 'LMM_log_effect_SE': se, 'Ratio_left_over_right': float(np.exp(beta)), 'CI95_lower': float(np.exp(beta - 1.96 * se)), 'CI95_upper': float(np.exp(beta + 1.96 * se)), 'LMM_p_asymptotic': float(2 * norm.sf(abs(beta / se))), 'LMM_random_variance': rv, 'LMM_residual_variance': resid, 'LMM_loglikelihood_REML': llf, 'LMM_optimizer': method, 'LMM_optimizer_disagreement': optimizer_disagreement, 'LMM_warnings': warn, 'LMM_status': status + '; Wald inference is asymptotic (few-mouse caution)'}

def analyze(df, feature):
    d = clean(df, feature)
    c = mouse_summaries(d, feature)
    row = {'Feature': feature, 'Comparison': f'{LEFT_GROUP} vs {RIGHT_GROUP}', 'Mouse_permutation_p': exact_p(c, feature), 'Mouse_ttest_t_statistic': mouse_ttest(c, feature)[0], 'Mouse_ttest_p_unadjusted': mouse_ttest(c, feature)[1], 'Mouse_ttest_type': 'Student (equal variance)' if TTEST_EQUAL_VAR else 'Welch (unequal variance)', 'Mouse_summary_difference_left_minus_right': float(c.loc[c.Group == LEFT_GROUP, feature].mean() - c.loc[c.Group == RIGHT_GROUP, feature].mean())}
    for g, side in [(LEFT_GROUP, 'left'), (RIGHT_GROUP, 'right')]:
        sub = d[d.Group == g]
        row[f'N_mito_{side}'] = len(sub)
        row[f'N_cells_{side}'] = sub.Cell_ID.nunique()
        row[f'N_mice_{side}'] = sub.Cluster_ID.nunique()
    row.update(stable_lmm(d, feature))
    return row

def export_excel_tables(table, output_path):
    """Export complete diagnostics and a publication table with Holm-adjusted LMM p-values."""
    pub = pd.DataFrame({'Mitochondrial feature': table['Feature'].map(lambda f: LABELS.get(f, f)), 'Comparison': table['Comparison'], 'PPC mice (cells; mitochondria)' if LEFT_GROUP == 'PPC' else f'{LEFT_GROUP} mice (cells; mitochondria)': [f'{int(r.N_mice_left)} ({int(r.N_cells_left)}; {int(r.N_mito_left):,})' for r in table.itertuples()], 'PCC mice (cells; mitochondria)' if RIGHT_GROUP == 'PCC' else f'{RIGHT_GROUP} mice (cells; mitochondria)': [f'{int(r.N_mice_right)} ({int(r.N_cells_right)}; {int(r.N_mito_right):,})' for r in table.itertuples()], 'LMM ratio (95% CI)': [f'{r.Ratio_left_over_right:.3f} ({r.CI95_lower:.3f}–{r.CI95_upper:.3f})' if pd.notna(r.Ratio_left_over_right) else 'NA' for r in table.itertuples()], 'LMM p (asymptotic, unadjusted)': table['LMM_p_asymptotic'], 'LMM p (Holm-adjusted)': table['LMM_p_Holm'], 'Mouse-level t-test p (unadjusted)': table['Mouse_ttest_p_unadjusted']})
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        for sheet_name, frame in [('Supplementary_table', pub), ('Full_results', table)]:
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
            ws.row_dimensions[1].height = 38
            for cell in ws[1]:
                cell.fill = PatternFill('solid', fgColor='17365D')
                cell.font = Font(bold=True, color='FFFFFF')
                cell.alignment = Alignment(wrap_text=True, vertical='center')
            for col_idx, col_name in enumerate(frame.columns, start=1):
                ws.column_dimensions[get_column_letter(col_idx)].width = min(45, max(18, len(str(col_name)) + 3))
                if ' p ' in f' {col_name} ' or col_name.startswith('LMM p') or col_name.endswith('_p_unadjusted'):
                    for row_idx in range(2, len(frame) + 2):
                        ws.cell(row_idx, col_idx).number_format = '0.000E+00'
    print('Saved Excel workbook:', output_path)

def configure():
    """Resolve input files and analysis options from the command line."""
    global LEFT_GROUP, RIGHT_GROUP, SELECTED, FEATURE, MOUSE_ID_COL, OUTPUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--left', choices=GROUPS, default=LEFT_GROUP)
    parser.add_argument('--right', choices=GROUPS, default=RIGHT_GROUP)
    parser.add_argument('--feature', choices=FEATURES_FOR_TABLE, default=FEATURE)
    parser.add_argument('--left-file', type=Path, help='Override the left group workbook')
    parser.add_argument('--right-file', type=Path, help='Override the right group workbook')
    parser.add_argument('--mouse-id-col', help='Column containing biological mouse identifiers')
    parser.add_argument('--one-cell-per-mouse', action='store_true', help='Confirm that each ImageName represents a distinct mouse within its group')
    args = parser.parse_args()
    if args.left == args.right:
        parser.error('Select two different groups.')
    if not args.mouse_id_col and (not args.one_cell_per_mouse):
        parser.error('Specify --mouse-id-col or confirm --one-cell-per-mouse.')
    LEFT_GROUP, RIGHT_GROUP = (args.left, args.right)
    SELECTED = [LEFT_GROUP, RIGHT_GROUP]
    FEATURE = args.feature
    MOUSE_ID_COL = args.mouse_id_col
    for group, override in zip(SELECTED, (args.left_file, args.right_file)):
        GROUPS[group]['file'] = override if override is not None else args.data_dir / GROUPS[group]['file']
    OUTPUT_DIR = args.output_dir or args.data_dir / 'results'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    configure()
    df = load()
    plot(df, FEATURE)
    table = pd.DataFrame([analyze(df, f) for f in FEATURES_FOR_TABLE])
    for source, target in [('Mouse_permutation_p', 'Mouse_permutation_p_Holm'), ('LMM_p_asymptotic', 'LMM_p_Holm')]:
        if source in table:
            valid = table[source].notna()
            if valid.any():
                table.loc[valid, target] = multipletests(table.loc[valid, source], method='holm')[1]
    for column in ('Ratio_left_over_right', 'CI95_lower', 'CI95_upper', 'LMM_p_asymptotic', 'LMM_p_Holm', 'Mouse_permutation_p_Holm'):
        if column not in table:
            table[column] = np.nan
    file = OUTPUT_DIR / f'Mixed_effects_{LEFT_GROUP}_vs_{RIGHT_GROUP}.csv'
    table.to_csv(file, index=False)
    export_excel_tables(table, OUTPUT_DIR / f'Supplementary_LMM_table_{LEFT_GROUP}_vs_{RIGHT_GROUP}.xlsx')
    print('\n', table.to_string(index=False), '\nSaved to', OUTPUT_DIR)
    print('IMPORTANT: LMM Wald CI/p are asymptotic and may be anti-conservative with few mice.')
    print('LMM Holm correction is across all features in FEATURES_FOR_TABLE, not just the plotted feature.')
    print('SUPPLEMENTARY PLOT: stars and numeric P use UNADJUSTED two-sided mouse-level t-test on per-mouse medians.')
    print('T-test requires independent mice, approximately normal mouse summaries, and equal variance for Student version.')
    print('Mouse permutation p assumes exchangeable independent mice; Holm adjustment applies to FEATURES_FOR_TABLE.')
    print('VERIFY PPC/PCC file assignments, and set MOUSE_ID_COL if any mouse contributes multiple cells.')
if __name__ == '__main__':
    main()
