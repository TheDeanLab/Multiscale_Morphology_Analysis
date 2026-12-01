"""Mouse-held-out classification and PCA. Modalities are sampled independently; pseudobulks are not biological replicates."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
INPUT_DIR = Path.cwd()
OUTPUT_DIR = INPUT_DIR / 'Figure4_unpaired_revision_results'
MAPPING_FILE = INPUT_DIR / 'Figure4_mouse_mapping_final(1).csv'
N_REPEATS = 1
GROUPS = ['Normal', 'CTNNB1', 'NRAS']
FILES = {'Normal': ('Normal_withSampleID.xlsx', 'curvature_results_normal.xlsx', 'normal_corrected_preExpansion.xlsx'), 'CTNNB1': ('Beta_withSampleID.xlsx', 'curvature_results_beta.xlsx', 'beta_corrected_Exm.xlsx'), 'NRAS': ('Nras_withSampleID.xlsx', 'curvature_results_nras.xlsx', 'Nras_corrected_preExpansion.xlsx')}
MORPH = ['Sphericity', 'SurfaceArea', 'Solidity', 'AspectRatio', 'Roughness', 'Volume', 'CompactNess', 'LongLength']
CURV = ['p95', 'median']
MITO = ['AvgDiameterFromVolume_um', 'Volume_um3', 'TotalSkeletonLength_um']
MODALITIES = {'Global': MORPH, 'Curvature': CURV, 'Mitochondria': MITO, 'Cell+Curvature': MORPH + CURV, 'Combined': MORPH + CURV + MITO}
N_PSEUDOBULKS = 50
N_MORPH, N_CURV, N_MITO = (4, 4, 120)
SEED = 20261121

def cell_key(v):
    s = str(v).strip()
    if s.lower().startswith('cell_'):
        s = s[5:]
    try:
        return str(int(float(s)))
    except (ValueError, TypeError):
        return s.lower()

def mouse_id(v):
    if pd.isna(v):
        return None
    s = str(v).strip()
    try:
        return str(int(float(s)))
    except (ValueError, TypeError):
        return s

def load_inputs(base, mapping):
    mapping = pd.read_csv(mapping, dtype=str)
    needed = {'Genotype', 'ImageName', 'SampleID'}
    if not needed.issubset(mapping.columns):
        raise ValueError(f'Mapping requires columns {needed}')
    if mapping.SampleID.isna().any() or (mapping.SampleID.str.strip() == '').any():
        missing = mapping.loc[mapping.SampleID.isna() | (mapping.SampleID.fillna('').str.strip() == ''), ['Genotype', 'ImageName']]
        raise ValueError('Unconfirmed mitochondrial mouse IDs; fill mapping CSV:\n' + missing.to_string(index=False))
    if mapping.duplicated(['Genotype', 'ImageName']).any():
        raise ValueError('Duplicate genotype/image mappings.')
    mapped = {(r.Genotype, str(r.ImageName).strip()): mouse_id(r.SampleID) for r in mapping.itertuples(index=False)}
    data = {}
    audit = []
    for g, (mf, cf, tf) in FILES.items():
        m = pd.read_excel(base / mf)
        c = pd.read_excel(base / cf)
        t = pd.read_excel(base / tf)
        for df, cols, desc in [(m, MORPH + ['cellID', 'SampleID'], 'morph'), (c, CURV + ['cell'], 'curv'), (t, MITO + ['ImageName'], 'mito')]:
            absent = set(cols) - set(df.columns)
            if absent:
                raise ValueError(f'{g} {desc}: missing {absent}')
        m = m.copy()
        c = c.copy()
        t = t.copy()
        m['CellKey'] = m['cellID'].map(cell_key)
        m['MouseID'] = m['SampleID'].map(mouse_id)
        if m.duplicated('CellKey').any():
            raise ValueError(f'{g}: ambiguous duplicate global cell IDs')
        if m['MouseID'].isna().any():
            raise ValueError(f'{g}: missing global SampleID')
        lookup = m.set_index('CellKey')['MouseID'].to_dict()
        c['CellKey'] = c['cell'].map(cell_key)
        c['MouseID'] = c['CellKey'].map(lookup)
        if c.duplicated('CellKey').any():
            raise ValueError(f'{g}: duplicate curvature cell IDs')
        unmatched = c.loc[c.MouseID.isna(), 'cell'].tolist()
        if unmatched:
            print(f'WARNING: {g}: excluding {len(unmatched)} unmatched curvature cells: {unmatched[:10]}')
        c = c.dropna(subset=['MouseID'])
        missing_image = t['ImageName'].isna() | t['ImageName'].astype(str).str.strip().isin(['', 'nan', 'None'])
        if missing_image.any():
            print(f'WARNING: {g}: dropping {int(missing_image.sum())} mitochondrial rows with missing ImageName')
            t = t.loc[~missing_image].copy()
        t['MouseID'] = t['ImageName'].astype(str).str.strip().map(lambda x: mapped.get((g, x)))
        if t.MouseID.isna().any():
            missing = sorted(t.loc[t.MouseID.isna(), 'ImageName'].astype(str).unique())
            raise ValueError(f'{g}: unmapped mitochondrial ImageName: {missing}')
        for df, features in [(m, MORPH), (c, CURV), (t, MITO)]:
            for f in features:
                df[f] = pd.to_numeric(df[f], errors='coerce')
            df.dropna(subset=features, inplace=True)
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.dropna(subset=features, inplace=True)
        gm = set(m.MouseID.unique())
        gc = set(c.MouseID.unique())
        gt = set(t.MouseID.unique())
        common = sorted(gm & gc & gt)
        if len(common) < 3:
            raise ValueError(f'{g}: only {len(common)} shared mouse IDs across modalities: global={sorted(gm)}, curvature={sorted(gc)}, mito={sorted(gt)}. Check mitochondrial mapping and curvature cell matches.')
        if len(common) != 3:
            raise ValueError(f'{g}: expected 3 shared mice; found {common}. Review study design before altering the fold strategy.')
        data[g] = {'Global': m, 'Curvature': c, 'Mitochondria': t, 'mice': common}
        for name, df in [('Global', m), ('Curvature', c), ('Mitochondria', t)]:
            for mouse, n in df.groupby('MouseID').size().items():
                audit.append({'Genotype': g, 'Modality': name, 'MouseID': mouse, 'N_objects': int(n), 'Included_in_all_modalities': mouse in common})
    return (data, pd.DataFrame(audit))

def summarize(df, cols, n, rng):
    x = df[cols].to_numpy(dtype=float)
    if len(x) == 0:
        raise ValueError('Empty sampling pool')
    indices = rng.integers(0, len(x), size=n)
    sample = x[indices]
    return np.concatenate([sample.mean(axis=0), sample.std(axis=0, ddof=0)])

def generate(data, mice_by_group, n_bulks, seed, modalities, n_mito=N_MITO):
    rng = np.random.default_rng(seed)
    records = []
    for g in GROUPS:
        for i in range(n_bulks):
            rec = {'Genotype': g, 'PseudoBulk': i, 'SourceMice': ';'.join(mice_by_group[g])}
            for mod, cols, n in [('Global', MORPH, N_MORPH), ('Curvature', CURV, N_CURV), ('Mitochondria', MITO, n_mito)]:
                if mod not in modalities:
                    continue
                pool = data[g][mod]
                pool = pool[pool.MouseID.isin(mice_by_group[g])]
                vals = summarize(pool, cols, n, rng)
                for col, val in zip([f'{mod}__{f}__{stat}' for stat in ['mean', 'sd'] for f in cols], vals):
                    rec[col] = val
            records.append(rec)
    return pd.DataFrame(records)

def features_for(mod):
    modalities = ['Global', 'Curvature', 'Mitochondria'] if mod == 'Combined' else ['Global', 'Curvature'] if mod == 'Cell+Curvature' else [mod]
    return [f'{m}__{f}__{s}' for m in modalities for s in ('mean', 'sd') for f in {'Global': MORPH, 'Curvature': CURV, 'Mitochondria': MITO}[m]]

def matched_draws(data, train_mice, test_mice, fold, rep, n_mito=N_MITO):
    """Generate identical multimodal draws for all models within a fold/repeat."""
    seed = SEED + fold * 10000 + rep * 100 + len('Combined')
    mods = ['Global', 'Curvature', 'Mitochondria']
    return (generate(data, train_mice, N_PSEUDOBULKS, seed, mods, n_mito),
            generate(data, test_mice, N_PSEUDOBULKS, seed + 1, mods, n_mito),
            SEED + fold * 1000 + rep)


def train_evaluate(train, test, mod, seed, columns=None, modality_weights=None):
    """Fit scaling, feature selection and classifier exclusively on training data."""
    cols = features_for(mod) if columns is None else list(columns)
    X = train[cols].to_numpy(float)
    Xt = test[cols].to_numpy(float)
    y = train.Genotype.to_numpy()
    yt = test.Genotype.to_numpy()
    scaler = StandardScaler().fit(X)
    X = scaler.transform(X)
    Xt = scaler.transform(Xt)
    weights = modality_weights if modality_weights is not None else {'Global': 1.0, 'Curvature': 1.7, 'Mitochondria': 1.7}
    w = np.array([weights[col.split('__')[0]] for col in cols])
    X = X * w
    Xt = Xt * w
    k = min(14, X.shape[1])
    select = SelectKBest(f_classif, k=k).fit(X, y)
    X = select.transform(X)
    Xt = select.transform(Xt)
    clf = RandomForestClassifier(n_estimators=400, random_state=seed, min_samples_leaf=1, n_jobs=-1)
    clf.fit(X, y)
    pred = clf.predict(Xt)
    importances = np.zeros(len(cols))
    importances[select.get_support(indices=True)] = clf.feature_importances_
    return (pred, [cols[i] for i in select.get_support(indices=True)], dict(zip(cols, importances)))

def run(data, out, repeats=15):
    folds = range(3)
    performance = []
    predictions = []
    selected = []
    importance_rows = []
    pca_frames = []
    for fold in folds:
        test_mice = {g: [data[g]['mice'][fold]] for g in GROUPS}
        train_mice = {g: [x for x in data[g]['mice'] if x not in test_mice[g]] for g in GROUPS}
        for g in GROUPS:
            assert not set(train_mice[g]) & set(test_mice[g])
        for rep in range(repeats):
            tr, te, model_seed = matched_draws(data, train_mice, test_mice, fold, rep)
            for mod in MODALITIES:
                pred, feat, imps = train_evaluate(tr, te, mod, model_seed)
                f1 = f1_score(te.Genotype, pred, labels=GROUPS, average='macro', zero_division=0)
                performance.append({'Fold': fold + 1, 'Repeat': rep + 1, 'Modality': mod, 'MacroF1': f1, 'Accuracy': accuracy_score(te.Genotype, pred), 'HeldoutMice': str(test_mice)})
                for g, yp in zip(te.Genotype, pred):
                    predictions.append({'Fold': fold + 1, 'Repeat': rep + 1, 'Modality': mod, 'True': g, 'Predicted': yp})
                for feature, value in imps.items():
                    importance_rows.append({'Fold': fold + 1, 'Repeat': rep + 1, 'Modality': mod, 'Feature': feature, 'Importance': value})
                for feature in feat:
                    selected.append({'Fold': fold + 1, 'Repeat': rep + 1, 'Modality': mod, 'SelectedFeature': feature})
                if mod == 'Combined' and rep == 0:
                    pca_frames.append((fold, tr, te))
    pd.DataFrame(importance_rows).to_csv(out / 'fold_feature_importance.csv', index=False)
    perf = pd.DataFrame(performance)
    perf.to_csv(out / 'heldout_fold_repeat_performance.csv', index=False)
    pd.DataFrame(predictions).to_csv(out / 'heldout_predictions.csv', index=False)
    pd.DataFrame(selected).to_csv(out / 'training_fold_selected_features.csv', index=False)
    fold_summary = perf.groupby(['Modality', 'Fold'], as_index=False).agg(MacroF1_mean=('MacroF1', 'mean'), MacroF1_min=('MacroF1', 'min'), MacroF1_max=('MacroF1', 'max'))
    fold_summary.to_csv(out / 'biological_fold_summary.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for j, mod in enumerate(MODALITIES):
        f = fold_summary[fold_summary.Modality == mod]
        x = np.full(len(f), j) + np.linspace(-0.11, 0.11, len(f))
        ax.scatter(x, f.MacroF1_mean, s=70, zorder=3, label=mod)
        ax.plot([j - 0.18, j + 0.18], [f.MacroF1_mean.mean()] * 2, color='black', lw=2)
    ax.set_xticks(range(len(MODALITIES)), list(MODALITIES))
    ax.set_ylim(0, 1.04)
    ax.set_ylabel('Held-out mouse fold macro-F1')
    ax.set_title('Descriptive comparison: 3 biological holdout folds')
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / 'Figure4D_mouse_heldout_descriptive.svg')
    plt.close(fig)
    pca_variance_rows = []
    for fold, tr, te in pca_frames:
        cols = features_for('Combined')
        scaler = StandardScaler().fit(tr[cols])
        pca = PCA(n_components=2, random_state=SEED).fit(scaler.transform(tr[cols]))
        pca_variance_rows.append({'Fold': fold + 1, 'PC1_percent': float(pca.explained_variance_ratio_[0] * 100), 'PC2_percent': float(pca.explained_variance_ratio_[1] * 100)})
        coords = pca.transform(scaler.transform(te[cols]))
        plot = pd.DataFrame(coords, columns=['PC1', 'PC2'])
        plot['Genotype'] = te.Genotype.to_numpy()
        plot['Fold'] = fold + 1
        plot['PseudoBulk'] = te.PseudoBulk.to_numpy()
        plot.to_csv(out / f'Figure4C_fold{fold + 1}_all_heldout_pseudobulks.csv', index=False)
        fig, ax = plt.subplots(figsize=(6, 5))
        for g, color in zip(GROUPS, ['#777777', '#d65f9e', '#3182bd']):
            sub = plot[plot.Genotype == g]
            ax.scatter(sub.PC1, sub.PC2, alpha=0.65, s=24, label=g, color=color)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')
        ax.set_title(f'Fold {fold + 1}: held-out mouse pseudobulks (n=50/group)')
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / f'Figure4C_fold{fold + 1}_all_points.svg')
        plt.close(fig)
    pd.DataFrame(pca_variance_rows).to_csv(out / 'Figure4C_PCA_explained_variance.csv', index=False)
    return fold_summary

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=INPUT_DIR)
    p.add_argument('--mapping', type=Path, default=MAPPING_FILE)
    p.add_argument('--out-dir', type=Path, default=OUTPUT_DIR)
    p.add_argument('--repeats', type=int, default=N_REPEATS)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data, audit = load_inputs(args.data_dir, args.mapping)
    audit.to_csv(args.out_dir / 'mouse_id_audit.csv', index=False)
    summary = run(data, args.out_dir, args.repeats)
    print(summary.to_string(index=False))
    print('Saved outputs to', args.out_dir)
if __name__ == '__main__':
    main()
