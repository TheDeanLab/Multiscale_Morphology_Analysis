"""Sensitivity to positive feature rescaling using matched pseudobulk draws. ANOVA F scores and tree splits are generally invariant to positive rescaling."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import Figure4_unpaired_analysis as core
WEIGHTS = {'Original (1:1.7:1.7)': (1.0, 1.7, 1.7), 'Equal (1:1:1)': (1.0, 1.0, 1.0), 'Low (1:0.5:0.5)': (1.0, 0.5, 0.5), 'High (1:2:2)': (1.0, 2.0, 2.0), 'Curvature-heavy (1:2:1)': (1.0, 2.0, 1.0), 'Mito-heavy (1:1:2)': (1.0, 1.0, 2.0), 'Inverse (1.7:1:1)': (1.7, 1.0, 1.0)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=core.INPUT_DIR)
    parser.add_argument('--mapping', type=Path, default=None)
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    mapping = args.mapping or args.data_dir / 'Figure4_mouse_mapping_final(1).csv'
    out = args.out_dir or args.data_dir / 'Figure4_unpaired_revision_results'
    out.mkdir(parents=True, exist_ok=True)
    data, _ = core.load_inputs(args.data_dir, mapping)
    rows = []
    features = []
    cols = core.features_for('Combined')
    for fold in range(3):
        test = {g: [data[g]['mice'][fold]] for g in core.GROUPS}
        train = {g: [x for x in data[g]['mice'] if x not in test[g]] for g in core.GROUPS}
        for rep in range(args.repeats):
            seed = core.SEED + fold * 10000 + rep * 100 + len('Combined')
            tr = core.generate(data, train, core.N_PSEUDOBULKS, seed, ['Global', 'Curvature', 'Mitochondria'])
            te = core.generate(data, test, core.N_PSEUDOBULKS, seed + 1, ['Global', 'Curvature', 'Mitochondria'])
            x = tr[cols].to_numpy(float)
            xt = te[cols].to_numpy(float)
            y = tr.Genotype.to_numpy()
            yt = te.Genotype.to_numpy()
            for label, weight in WEIGHTS.items():
                wmap = dict(zip(['Global', 'Curvature', 'Mitochondria'], weight))
                w = np.array([wmap[c.split('__')[0]] for c in cols])
                scaler = StandardScaler().fit(x)
                a = scaler.transform(x) * w
                b = scaler.transform(xt) * w
                selector = SelectKBest(f_classif, k=min(14, len(cols))).fit(a, y)
                chosen = tuple(np.array(cols)[selector.get_support()])
                rf = RandomForestClassifier(n_estimators=400, random_state=core.SEED + fold * 1000 + rep, min_samples_leaf=1, n_jobs=-1)
                rf.fit(selector.transform(a), y)
                pred = rf.predict(selector.transform(b))
                rows.append(dict(WeightConfig=label, GlobalWeight=weight[0], CurvatureWeight=weight[1], MitoWeight=weight[2], Fold=fold + 1, Repeat=rep + 1, MacroF1=f1_score(yt, pred, labels=core.GROUPS, average='macro', zero_division=0), SelectedFeatures=';'.join(chosen)))
    result = pd.DataFrame(rows)
    result.to_csv(out / 'Supplement_weight_sensitivity_all_evaluations.csv', index=False)
    fold = result.groupby(['WeightConfig', 'Fold'], as_index=False).MacroF1.mean()
    table = fold.groupby('WeightConfig', as_index=False).agg(MeanMacroF1=('MacroF1', 'mean'), FoldSD=('MacroF1', 'std'), MinFold=('MacroF1', 'min'), MaxFold=('MacroF1', 'max'))
    table['MeanMacroF1_percent'] = table.MeanMacroF1 * 100
    table.to_csv(out / 'Supplement_weight_sensitivity_summary.csv', index=False)
    equal = result[result.WeightConfig == 'Original (1:1.7:1.7)'].set_index(['Fold', 'Repeat'])
    compare = result.join(equal[['MacroF1', 'SelectedFeatures']], on=['Fold', 'Repeat'], rsuffix='_equal')
    compare['AbsoluteF1Difference'] = abs(compare.MacroF1 - compare.MacroF1_equal)
    compare['SameSelectedFeatures'] = compare.SelectedFeatures == compare.SelectedFeatures_equal
    compare[['WeightConfig', 'Fold', 'Repeat', 'AbsoluteF1Difference', 'SameSelectedFeatures']].to_csv(out / 'Supplement_weight_sensitivity_differences.csv', index=False)
    order = list(WEIGHTS)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    means = table.set_index('WeightConfig').loc[order]
    ax.barh(range(len(order)), means.MeanMacroF1_percent, color=['#2C6388' if x == order[0] else '#A9D1E3' for x in order])
    for i, config in enumerate(order):
        v = fold[fold.WeightConfig == config].sort_values('Fold').MacroF1 * 100
        ax.scatter(v, [i] * len(v), color='#444444', s=20, zorder=3)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel('Mouse-held-out macro-F1 (%)')
    ax.set_xlim(0, 105)
    ax.invert_yaxis()
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ('svg',):
        fig.savefig(out / f'Supplement_weight_sensitivity.{ext}', dpi=350, bbox_inches='tight')
    plt.close(fig)
    print(table.to_string(index=False))
    print('Max absolute F1 difference:', compare.AbsoluteF1Difference.max())
    print('All selected features identical:', compare.SameSelectedFeatures.all())
if __name__ == '__main__':
    main()
