"""Run Figure 4 quantitative analysis and export SVG figures."""
import argparse
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import Figure4_unpaired_analysis
import Figure4_unpaired_weight_sensitivity
import Figure4_unpaired_pseudobulk_sensitivity
import Figure4_unpaired_plotting
import Figure4_extra_metrics

def call_main(module, argv):
    original = sys.argv
    try:
        sys.argv = [original[0]] + argv
        module.main()
    finally:
        sys.argv = original
USER_INPUT_FOLDER = Path.cwd()

def main():
    parser = argparse.ArgumentParser(description='Figure 4 analysis, sensitivities, and SVG plots')
    parser.add_argument('--data-dir', type=Path, default=USER_INPUT_FOLDER, help='Folder with nine Excel inputs')
    parser.add_argument('--mapping', type=Path, default=None, help='Mouse mapping CSV')
    parser.add_argument('--out-dir', type=Path, default=None, help='Results folder')
    parser.add_argument('--repeats', type=int, default=1, help='1 for testing; 15 for final resampling sensitivity')
    parser.add_argument('--plots-only', action='store_true', help='Only regenerate plots from existing CSVs')
    parser.add_argument('--skip-weight', action='store_true')
    parser.add_argument('--skip-extra', action='store_true', help='Skip precision, recall, accuracy, confusion matrices and ablation')
    parser.add_argument('--run-size', action='store_true', help='Run mitochondrial pseudobulk-size sensitivity (computationally expensive)')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be >= 1')
    base = args.data_dir.resolve()
    out = (args.out_dir or base / 'Figure4_unpaired_revision_results').resolve()
    mapping = args.mapping or base / 'Figure4_mouse_mapping_final.csv'
    if args.mapping is None and (not mapping.exists()):
        mapping = base / 'Figure4_mouse_mapping_final(1).csv'
    mapping = mapping.resolve()
    import matplotlib as mpl
    mpl.rcParams['svg.fonttype'] = 'none'
    mpl.rcParams['pdf.fonttype'] = 42
    print('INPUT FOLDER :', base)
    print('MOUSE MAPPING:', mapping)
    print('OUTPUT FOLDER:', out)
    if not args.plots_only:
        if not base.is_dir():
            raise FileNotFoundError(f'Input folder not found: {base}')
        if not mapping.is_file():
            raise FileNotFoundError(f'Mouse mapping CSV not found: {mapping}')
        expected = [filename for triple in Figure4_unpaired_analysis.FILES.values() for filename in triple]
        missing = [filename for filename in expected if not (base / filename).is_file()]
        if missing:
            raise FileNotFoundError('Missing input Excel files in ' + str(base) + ':\n' + '\n'.join(missing))
    out.mkdir(parents=True, exist_ok=True)
    core = Figure4_unpaired_analysis
    core.INPUT_DIR = base
    core.OUTPUT_DIR = out
    core.MAPPING_FILE = mapping
    if not args.plots_only:
        print('STEP 1: Main mouse-held-out analysis')
        call_main(core, ['--data-dir', str(base), '--mapping', str(mapping), '--out-dir', str(out), '--repeats', str(args.repeats)])
        if not args.skip_weight:
            print('STEP 2: Weight sensitivity')
            weights = Figure4_unpaired_weight_sensitivity
            call_main(weights, ['--data-dir', str(base), '--mapping', str(mapping), '--out-dir', str(out), '--repeats', str(args.repeats)])
        if args.run_size:
            print('STEP 3: Mitochondrial pseudobulk-size sensitivity')
            size = Figure4_unpaired_pseudobulk_sensitivity
            call_main(size, ['--data-dir', str(base), '--mapping', str(mapping), '--out-dir', str(out), '--repeats', str(args.repeats)])
    if not args.skip_extra and (not args.plots_only):
        print('STEP 4: Additional metrics, confusion matrices and mitochondrial ablation')
        additional = Figure4_extra_metrics
        call_main(additional, ['--data-dir', str(base), '--mapping', str(mapping), '--out-dir', str(out), '--repeats', str(args.repeats)])
    if not args.plots_only and not args.skip_extra:
        primary = pd.read_csv(out / 'heldout_predictions.csv').rename(columns={'Modality': 'Condition'})
        extra = pd.read_csv(out / 'all_heldout_predictions.csv')
        keys = ['Fold', 'Repeat', 'Condition', 'True', 'Predicted']
        for condition in core.MODALITIES:
            a = primary.loc[primary.Condition == condition, keys].reset_index(drop=True)
            b = extra.loc[extra.Condition == condition, keys].reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b)
        a = extra.loc[extra.Condition == 'Combined', keys].reset_index(drop=True)
        b = extra.loc[extra.Condition == 'Ablation Combined: Full mitochondrial set', keys].reset_index(drop=True)
        b['Condition'] = 'Combined'
        pd.testing.assert_frame_equal(a, b)
        print('PASS: primary and ablation predictions agree.')
    print('STEP 5: Regenerate feature-importance summary and SVG figures')
    imp_file = out / 'fold_feature_importance.csv'
    if not imp_file.exists():
        raise FileNotFoundError(f'Missing {imp_file}. Run without --plots-only first.')
    imp = pd.read_csv(imp_file)
    combined = imp.loc[imp['Modality'] == 'Combined']
    if combined.empty:
        raise ValueError('No Combined rows in fold_feature_importance.csv')
    fold_imp = combined.groupby(['Feature', 'Fold'], as_index=False)['Importance'].mean()
    summary = fold_imp.groupby('Feature')['Importance'].agg(MeanImportance='mean', FoldSDImportance='std').fillna(0).reset_index()
    summary.to_csv(out / 'Figure4E_importance_summary.csv', index=False)
    plotting = Figure4_unpaired_plotting
    plotting.ROOT = base
    plotting.RESULTS_DIR = out
    plotting.IMPORTANCE_CSV = out / 'Figure4E_importance_summary.csv'
    plotting.OUTPUT_DIR = out / 'publication_figures'
    call_main(plotting, [])
    if not args.skip_extra and args.plots_only:
        files = [out / 'metrics_by_biological_fold.csv', out / 'all_metrics_by_fold_repeat.csv', out / 'all_heldout_predictions.csv']
        if all((p.exists() for p in files)):
            additional = Figure4_extra_metrics
            additional.make_plots(pd.read_csv(files[0]), pd.read_csv(files[1]), pd.read_csv(files[2]), out)
        else:
            print('Additional metric CSVs not found; run without --plots-only to generate them.')
    print('DONE. SVG figures:', out / 'publication_figures', 'and', out)
if __name__ == '__main__':
    main()
