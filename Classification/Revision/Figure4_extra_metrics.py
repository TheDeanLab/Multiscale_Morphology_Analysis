"""Classification metrics, pooled confusion matrices and mitochondrial feature ablation."""
from Figure4_unpaired_analysis import *
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
import matplotlib as mpl
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['font.family'] = 'DejaVu Sans'
mpl.rcParams['font.size'] = 9
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['savefig.facecolor'] = 'white'
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['xtick.direction'] = 'out'
mpl.rcParams['ytick.direction'] = 'out'
USER_INPUT_FOLDER = Path.cwd()
USER_MAPPING_FILE = USER_INPUT_FOLDER / 'Figure4_mouse_mapping_final(1).csv'
USER_OUTPUT_FOLDER = USER_INPUT_FOLDER / 'Figure4_additional_metrics_results'
ABLATION = {'Full mitochondrial set': MITO, 'Without diameter': [f for f in MITO if f != 'AvgDiameterFromVolume_um'], 'Without volume': [f for f in MITO if f != 'Volume_um3'], 'Without skeleton length': [f for f in MITO if f != 'TotalSkeletonLength_um']}

def fit_predict_subset(train, test, columns, seed):
    """Fit preprocessing and selection using training data only."""
    x_train = train[columns].to_numpy(float)
    x_test = test[columns].to_numpy(float)
    y_train = train['Genotype'].to_numpy()
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_test = scaler.transform(x_test)
    weights = {'Global': 1.0, 'Curvature': 1.7, 'Mitochondria': 1.7}
    multipliers = np.array([weights[c.split('__')[0]] for c in columns])
    x_train *= multipliers
    x_test *= multipliers
    selector = SelectKBest(f_classif, k=min(14, len(columns))).fit(x_train, y_train)
    x_train = selector.transform(x_train)
    x_test = selector.transform(x_test)
    clf = RandomForestClassifier(n_estimators=400, random_state=seed, min_samples_leaf=1, n_jobs=-1)
    clf.fit(x_train, y_train)
    return clf.predict(x_test)

def metrics_row(truth, predicted):
    return {'MacroPrecision': precision_score(truth, predicted, labels=GROUPS, average='macro', zero_division=0), 'MacroRecall': recall_score(truth, predicted, labels=GROUPS, average='macro', zero_division=0), 'MacroF1': f1_score(truth, predicted, labels=GROUPS, average='macro', zero_division=0), 'OverallAccuracy': accuracy_score(truth, predicted)}

def run_additional(data, out, repeats):
    metric_rows, prediction_rows = ([], [])
    for fold in range(3):
        test_mice = {g: [data[g]['mice'][fold]] for g in GROUPS}
        train_mice = {g: [m for m in data[g]['mice'] if m not in test_mice[g]] for g in GROUPS}
        for g in GROUPS:
            assert set(test_mice[g]).isdisjoint(train_mice[g])
        for rep in range(repeats):
            seed = SEED + fold * 10000 + rep * 100
            train = generate(data, train_mice, N_PSEUDOBULKS, seed, ['Global', 'Curvature', 'Mitochondria'])
            test = generate(data, test_mice, N_PSEUDOBULKS, seed + 1, ['Global', 'Curvature', 'Mitochondria'])
            conditions = {name: features_for(name) for name in MODALITIES}
            for label, retained in ABLATION.items():
                for context in ['Mitochondria', 'Combined']:
                    prefix = [] if context == 'Mitochondria' else features_for('Cell+Curvature')
                    mito_columns = [f'Mitochondria__{feature}__{stat}' for stat in ('mean', 'sd') for feature in retained]
                    conditions[f'Ablation {context}: {label}'] = prefix + mito_columns
            for condition, columns in conditions.items():
                pred = fit_predict_subset(train, test, columns, seed + 17)
                truth = test['Genotype'].to_numpy()
                kind = 'Ablation' if condition.startswith('Ablation ') else 'Primary'
                metric_rows.append({'Fold': fold + 1, 'Repeat': rep + 1, 'Condition': condition, 'Analysis': kind, **metrics_row(truth, pred)})
                prediction_rows.extend(({'Fold': fold + 1, 'Repeat': rep + 1, 'Condition': condition, 'Analysis': kind, 'True': str(t), 'Predicted': str(p)} for t, p in zip(truth, pred)))
            print(f'Finished fold {fold + 1}/3, repeat {rep + 1}/{repeats}', flush=True)
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    metrics.to_csv(out / 'all_metrics_by_fold_repeat.csv', index=False)
    predictions.to_csv(out / 'all_heldout_predictions.csv', index=False)
    score_cols = ['MacroPrecision', 'MacroRecall', 'MacroF1', 'OverallAccuracy']
    fold_summary = metrics.groupby(['Analysis', 'Condition', 'Fold'], as_index=False)[score_cols].mean()
    fold_summary.to_csv(out / 'metrics_by_biological_fold.csv', index=False)
    summary = fold_summary.groupby(['Analysis', 'Condition'], as_index=False)[score_cols].mean()
    summary.to_csv(out / 'mean_metrics_across_three_folds.csv', index=False)
    for context in ['Mitochondria', 'Combined']:
        full = metrics.loc[metrics.Condition == f'Ablation {context}: Full mitochondrial set', ['Fold', 'Repeat'] + score_cols].set_index(['Fold', 'Repeat'])
        diffs = []
        for condition in ABLATION:
            if condition == 'Full mitochondrial set':
                continue
            sub = metrics.loc[metrics.Condition == f'Ablation {context}: {condition}', ['Fold', 'Repeat'] + score_cols].set_index(['Fold', 'Repeat'])
            delta = sub[score_cols] - full[score_cols]
            delta = delta.reset_index()
            delta.insert(0, 'Ablation', condition)
            delta.insert(0, 'Context', context)
            diffs.append(delta)
        pd.concat(diffs).to_csv(out / f'ablation_delta_{context.lower()}.csv', index=False)
    confusion_rows = []
    for condition in metrics.loc[metrics.Analysis == 'Primary', 'Condition'].unique():
        for fold in [1, 2, 3, 'All folds']:
            subset = predictions[predictions.Condition == condition]
            if fold != 'All folds':
                subset = subset[subset.Fold == fold]
            cm = confusion_matrix(subset['True'], subset.Predicted, labels=GROUPS)
            for i, actual in enumerate(GROUPS):
                for j, predicted in enumerate(GROUPS):
                    confusion_rows.append({'Condition': condition, 'Fold': fold, 'True': actual, 'Predicted': predicted, 'Count': int(cm[i, j]), 'RowPercent': 100 * cm[i, j] / cm[i].sum() if cm[i].sum() else 0})
    pd.DataFrame(confusion_rows).to_csv(out / 'confusion_matrices_counts_percent.csv', index=False)
    make_plots(fold_summary, metrics, predictions, out)
    return summary

def save_svg(fig, path):
    fig.savefig(path, format='svg', bbox_inches='tight')
    plt.close(fig)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
METRICS = ['MacroPrecision', 'MacroRecall', 'MacroF1', 'OverallAccuracy']
MODELS = ['Global', 'Curvature', 'Mitochondria', 'Cell+Curvature', 'Combined']
ABLATIONS = ['Full mitochondrial set', 'Without diameter', 'Without volume', 'Without skeleton length']
NAMES = {'Global': 'Cell', 'Curvature': 'Curvature', 'Mitochondria': 'Mitochondria', 'Cell+Curvature': 'Cell + curvature', 'Combined': 'All combined'}

def setup():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.linewidth': 0.75, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})

def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=3, width=0.7, direction='out')
    ax.grid(axis='x', alpha=0.16, zorder=0)

def draw(ax, values, labels, color, metric='MacroF1', range_mode='auto'):
    stats = []
    for label in labels:
        v = values[label]
        assert len(v) == 3 and np.isfinite(v).all(), (label, v)
        stats.append((v.mean() * 100, v.std(ddof=1) * 100, v * 100))
    lows = [m - s for m, s, _ in stats]
    highs = [m + s for m, s, _ in stats]
    lo = max(0, min(lows) - 4)
    hi = min(108, max(highs) + 4)
    if hi - lo < 12:
        center = (hi + lo) / 2
        lo = max(0, center - 6)
        hi = min(108, center + 6)
    for i, (m, s, v) in enumerate(stats):
        y = len(labels) - 1 - i
        ax.barh(y, m - lo, left=lo, height=0.48, color=color, alpha=0.2, edgecolor='none', zorder=1)
        ax.errorbar(m, y, xerr=s, fmt='s', markersize=5.3, color=color, ecolor='#111827', elinewidth=2.0, capsize=6, capthick=2.0, zorder=6)
        ax.scatter(v, y + np.array([-0.14, 0, 0.14]), s=18, facecolor='white', edgecolor=color, linewidth=0.9, zorder=7)
        ax.text(min(hi - 0.5, m + s + 1.2), y + 0.24, f'{m:.1f} ± {s:.1f}', fontsize=7.5, ha='right' if m + s + 12 > hi else 'left', va='bottom', color='#263238')
    ax.set_yticks(range(len(labels)), labels[::-1])
    ax.set_xlim(lo, hi)
    ax.set_xlabel('Held-out macro-F1 (%)' if metric == 'MacroF1' else metric.replace('Macro', 'Macro ').replace('Overall', 'Overall ') + ' (%)')
    style(ax)

def make_plots(fold_summary, metrics, predictions, out):
    setup()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    main = fold_summary[fold_summary.Analysis == 'Primary']
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), layout='constrained')
    for ax, metric in zip(axes.flat, METRICS):
        vals = [main.loc[main.Condition == model].sort_values('Fold')[metric].to_numpy(float) * 100 for model in MODELS]
        if any((len(v) != 3 for v in vals)):
            raise ValueError('Expected three biological folds per model')
        means = np.array([v.mean() for v in vals])
        sds = np.array([v.std(ddof=1) for v in vals])
        x = np.arange(len(MODELS))
        ax.bar(x, means, width=0.63, color='#A9CADB', edgecolor='#3E5261', linewidth=0.55, zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt='none', ecolor='#18252F', elinewidth=1.05, capsize=3.2, capthick=1.05, zorder=5)
        for i, v in enumerate(vals):
            ax.scatter(np.full(3, i) + np.array([-0.11, 0, 0.11]), v, s=11, facecolors='white', edgecolors='#344C5C', linewidths=0.55, zorder=6)
        ax.set_xticks(x, [NAMES[m].replace(' + ', ' +\n') for m in MODELS])
        ax.set_ylim(0, 110)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_ylabel(metric.replace('Macro', 'Macro ').replace('Overall', 'Overall ') + ' (%)')
        ax.set_title(metric.replace('Macro', 'Macro ').replace('Overall', 'Overall '), loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(direction='out', length=2.5, width=0.55)
        ax.grid(axis='y', alpha=0.13, zorder=0)
        for text_obj in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            text_obj.set_fontsize(6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.55)
    fig.suptitle('Classification performance (mean ± SD; 3 held-out mouse folds)', fontsize=6)
    fig.savefig(out / 'Supplement_classification_four_metrics.svg', bbox_inches='tight')
    fig.savefig(out / 'Supplement_classification_four_metrics_preview.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    for context in ['Mitochondria', 'Combined']:
        sub = fold_summary[fold_summary.Condition.str.startswith(f'Ablation {context}: ')]
        vals = {name: sub.loc[sub.Condition == f'Ablation {context}: {name}'].sort_values('Fold').MacroF1.to_numpy(float) for name in ABLATIONS}
        fig, ax = plt.subplots(figsize=(8.2, 3.7), layout='constrained')
        draw(ax, vals, ABLATIONS, '#397e69')
        ax.set_title(f'{context} feature ablation | mean ± SD across 3 held-out mouse folds', fontsize=11, loc='left')
        fig.savefig(out / f'Supplement_mitochondrial_ablation_{context}.svg', bbox_inches='tight')
        plt.close(fig)
    from sklearn.metrics import confusion_matrix
    groups = ['Normal', 'CTNNB1', 'NRAS']
    for context in ['Combined', 'Mitochondria']:
        sub = predictions[predictions.Condition == context]
        cm = confusion_matrix(sub['True'], sub['Predicted'], labels=groups)
        p = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.6, 4.5), layout='constrained')
        im = ax.imshow(p, vmin=0, vmax=100, cmap='Blues')
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{p[i, j]:.1f}%\n(n={cm[i, j]})', ha='center', va='center', fontsize=10, color='white' if p[i, j] > 55 else '#17202a')
        ax.set_xticks(range(3), groups)
        ax.set_yticks(range(3), groups)
        ax.set_xlabel('Predicted genotype')
        ax.set_ylabel('True genotype')
        ax.set_title(f'{context}: pooled held-out pseudobulk predictions', fontsize=11)
        fig.colorbar(im, ax=ax, label='Row-normalized (%)', shrink=0.8)
        fig.savefig(out / f'Supplement_confusion_matrix_{context}.svg', bbox_inches='tight')
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description='Additional Figure 4 metrics and mitochondrial ablation')
    parser.add_argument('--data-dir', type=Path, default=USER_INPUT_FOLDER)
    parser.add_argument('--mapping', type=Path, default=None)
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    base = args.data_dir
    mapping = args.mapping or base / 'Figure4_mouse_mapping_final(1).csv'
    out = args.out_dir or base / 'Figure4_unpaired_revision_results'
    if args.repeats < 1:
        parser.error('--repeats must be >= 1')
    missing = [f for triple in FILES.values() for f in triple if not (base / f).is_file()]
    if missing:
        raise FileNotFoundError('Missing input Excel files:\n' + '\n'.join(missing))
    if not mapping.is_file():
        raise FileNotFoundError(f'Mouse mapping file not found: {mapping}')
    out.mkdir(parents=True, exist_ok=True)
    print('INPUT:', base, '\nMAPPING:', mapping, '\nOUTPUT:', out)
    data, audit = load_inputs(base, mapping)
    audit.to_csv(out / 'mouse_id_audit.csv', index=False)
    summary = run_additional(data, out, args.repeats)
    print('\nDONE. Mean descriptive performance across three held-out folds:\n')
    print(summary.to_string(index=False))
    print('\nCSV and editable-text SVG files saved to:', out)
if __name__ == '__main__':
    main()
