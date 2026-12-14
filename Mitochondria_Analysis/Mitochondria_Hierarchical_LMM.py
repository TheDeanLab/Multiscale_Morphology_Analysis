"""Render a publication-style table of selected mitochondrial LMM ratios."""
from pathlib import Path
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from statsmodels.formula.api import mixedlm
FEATURE = 'AvgDiameterFromVolume_um'
SELECTED_FEATURES = ['AvgDiameterFromVolume_um', 'Volume_um3', 'TotalSkeletonLength_um']
FEATURES_FOR_TABLE = ['AvgDiameterFromVolume_um', 'Volume_um3', 'MajorAxisLength_um', 'TotalSkeletonLength_um', 'backbone_length_um']
CELL_ID_COL = 'ImageName'
# ImageName may substitute for mouse ID only when each cell is from a distinct mouse.
MOUSE_ID_COL = None
MAPPING_FILE = None
PAIRED = False
LEFT_GROUP, RIGHT_GROUP = ('NRAS', 'NRAS_normal')
AGGREGATION = 'median'
# Welch two-sided t-test on mouse-level medians; plot P values are unadjusted.
TTEST_EQUAL_VAR = False
SHOW_NUMERIC_P = True
PLOT_MITO_DOTS = False
MAX_MITO_DOTS = 400
GROUPS = {'NRAS_normal': {'file': 'Nras_normal_corrected_Exm.xlsx', 'color': '#7f7f7f', 'dark': '#4d4d4d'}, 'Normal': {'file': 'normal_corrected_Exm.xlsx', 'color': '#7f7f7f', 'dark': '#4d4d4d'}, 'CTNNB1': {'file': 'beta_corrected_Exm.xlsx', 'color': '#e377c2', 'dark': '#c44e9b'}, 'NRAS': {'file': 'Nras_corrected_Exm.xlsx', 'color': '#1f77b4', 'dark': '#0f4c81'}, 'PPC': {'file': 'PPC_corrected_ExM.xlsx', 'color': '#D8B4F8', 'dark': '#7b3fcf'}, 'PCC': {'file': 'PCC_corrected_ExM.xlsx', 'color': '#ADD8E6', 'dark': '#1f77b4'}}
OUTPUT_DIR = Path('results')
LABELS = {'AvgDiameterFromVolume_um': 'Mitochondrial diameter (µm)', 'Volume_um3': 'Mitochondrial volume (µm³)', 'MajorAxisLength_um': 'Major axis length (µm)', 'TotalSkeletonLength_um': 'Mitochondrial skeleton length (µm)', 'backbone_length_um': 'Backbone length (µm)'}
SELECTED = [LEFT_GROUP, RIGHT_GROUP]

def load():
    mapping = pd.read_csv(MAPPING_FILE, dtype=str) if MAPPING_FILE.suffix.lower() == '.csv' else pd.read_excel(MAPPING_FILE, dtype=str)
    required = ['Genotype', 'ImageName', 'SampleID']
    if not set(required).issubset(mapping.columns):
        raise ValueError(f'Mapping requires columns: {required}')
    mapping = mapping[required].copy()
    for col in required:
        mapping[col] = mapping[col].str.strip()
    if mapping.isna().any().any() or mapping.eq('').any().any():
        raise ValueError('Missing values in mouse mapping')
    mapping['Genotype'] = mapping['Genotype'].str.casefold()
    mapping = mapping.drop_duplicates()
    if mapping.duplicated(['Genotype', 'ImageName']).any():
        raise ValueError('Conflicting mouse assignments in mapping')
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
        lookup = mapping.loc[mapping.Genotype == g.casefold()].set_index('ImageName')['SampleID']
        d['SampleID'] = d[CELL_ID_COL].astype(str).str.strip().map(lookup)
        if d['SampleID'].isna().any():
            missing = d.loc[d.SampleID.isna(), CELL_ID_COL].unique().tolist()
            raise ValueError(f'{g}: missing mouse mapping for {missing}. Add explicit Genotype, ImageName, SampleID rows to {MAPPING_FILE}.')
        d['Cluster_ID'] = d['SampleID'] if PAIRED else g + '::' + d['SampleID']
        print(f'{g}: {len(d)} mitochondria, {d.Cell_ID.nunique()} cells, {d.Cluster_ID.nunique()} mice')
        chunks.append(d)
    result = pd.concat(chunks, ignore_index=True)
    if PAIRED:
        ids = [set(result.loc[result.Group == g, 'Cluster_ID']) for g in SELECTED]
        if ids[0] != ids[1]:
            raise ValueError('Paired analysis requires matching biological mouse IDs in both groups.')
    return result

def clean(df, feature):
    if feature not in df:
        raise KeyError(f'Missing feature {feature}')
    d = df[['Group', 'Cell_ID', 'Cluster_ID', feature]].copy()
    d[feature] = pd.to_numeric(d[feature], errors='coerce')
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=[feature])

def stable_lmm(d, feature):
    """Log-scale random-intercept LMM; asymptotic uncertainty, not small-sample corrected."""
    if (d[feature] <= 0).any():
        return {'LMM_status': 'SKIPPED: nonpositive observations; log LMM not suitable'}
    d = d.copy()
    d['log_y'] = np.log(d[feature])
    d['Group'] = pd.Categorical(d['Group'], categories=[RIGHT_GROUP, LEFT_GROUP])
    term = f'C(Group)[T.{LEFT_GROUP}]'
    n_mice = d['Cluster_ID'].nunique()
    if n_mice < (2 if PAIRED else 4) or d.groupby('Group', observed=True)['Cluster_ID'].nunique().min() < 2:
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


# Edit FEATURE above or use --feature. Ratios are numerator / denominator.
COMPARISONS = [("PPC", "PCC", "PP / PC"),
               ("Normal", "CTNNB1", "Normal / CTNNB1"),
               ("NRAS_normal", "NRAS", "NRAS_normal / NRAS")]

def main():
    global LEFT_GROUP, RIGHT_GROUP, SELECTED, PAIRED, MAPPING_FILE, OUTPUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--mapping-file', type=Path)
    parser.add_argument('--feature', '--features', nargs='+', choices=FEATURES_FOR_TABLE, default=SELECTED_FEATURES)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--paired', nargs='+', choices=['PP_PC','Normal_CTNNB1','Normal_NRAS'], default=[], help='Only comparisons with confirmed shared biological mice.')
    args = parser.parse_args()
    MAPPING_FILE = args.mapping_file or args.data_dir / 'mouse_mapping.csv'
    OUTPUT_DIR = args.output_dir or args.data_dir / 'results'
    for g in GROUPS:
        GROUPS[g]['file'] = args.data_dir / GROUPS[g]['file']
    features = list(dict.fromkeys(args.feature))
    cells = [[LABELS[f]] for f in features]
    for (LEFT_GROUP, RIGHT_GROUP, label), key in zip(COMPARISONS, ['PP_PC','Normal_CTNNB1','Normal_NRAS']):
        SELECTED = [LEFT_GROUP, RIGHT_GROUP]
        PAIRED = key in args.paired
        df = load()
        for i, feature in enumerate(features):
            d = clean(df, feature)
            ids = [set(d.loc[d.Group == g, 'Cluster_ID']) for g in SELECTED]
            if min(map(len, ids)) < 2 or (PAIRED and ids[0] != ids[1]):
                raise ValueError(f'{label}: insufficient or unmatched mice for {feature}')
            r = stable_lmm(d, feature)
            print(label, feature, r['LMM_status'], r.get('LMM_warnings',''))
            if 'Ratio_left_over_right' not in r:
                raise RuntimeError(f'{label}, {feature}: {r["LMM_status"]}')
            ratio, lo, hi = [r[k] for k in ('Ratio_left_over_right','CI95_lower','CI95_upper')]
            cells[i].append(f'{ratio:.3f} ({lo:.3f}–{hi:.3f})')
    matplotlib.rcParams['svg.fonttype'] = 'none'
    fig, ax = plt.subplots(figsize=(8.8, 0.9 + 0.56*(len(features)+1)))
    ax.axis('off')
    ax.set_title('Hierarchical linear mixed-effects model', fontsize=12, fontweight='bold', pad=12)
    headers = ['Mitochondrial feature'] + [c[2]+'\nRatio (95% CI)' for c in COMPARISONS]
    table = ax.table(cellText=cells, colLabels=headers, cellLoc='center', colWidths=[.34,.22,.22,.22], bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r,c), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_linewidth(1.2)
        cell.PAD = .04
        if r == 0:
            cell.set_facecolor('#17364b')
            cell.set_text_props(color='white', weight='bold')
        else:
            cell.set_facecolor('#edf2f5' if r%2 else '#f7f9fa')
        if c == 0:
            cell.get_text().set_ha('left')
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ('svg','png'):
        fig.savefig(OUTPUT_DIR / f'LMM_ratio_table.{ext}', dpi=600, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved table. Wald confidence intervals are asymptotic; caution with few mice.')

if __name__ == '__main__':
    main()
