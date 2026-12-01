"""Directional expansion factors and landmark residual distortion (Supplementary Fig. S1I).
Dependencies: numpy, pandas, matplotlib, scipy, statsmodels, openpyxl.
Run: python plot_landmark_EF.py
X/Y landmark coordinates are Fiji calibrated micrometers; Z is slice number (0.15 um).
"""
from pathlib import Path
import itertools
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests


def main():
    # ================= INPUT / OUTPUT SETTINGS =================
    # Edit these paths to point to your own Windows folders.
    # Leave them as None to use the folder containing this script.
    INPUT_DIR = None    # Example: r'D:\Expansion\Registration\Results'
    OUTPUT_DIR = None   # Example: r'D:\Expansion\Registration\Figures'
    EF_FILENAME = 'all_isotropy_metrics.xlsx'
    LANDMARK_FILENAME = 'all_sample_multichannel_landmarks.xlsx'

    # Optional command-line overrides:
    # python plot_landmark_EF.py --input-dir "D:\Data" --output-dir "D:\Figures"
    parser = argparse.ArgumentParser(description='Plot EF and per-landmark RMS from Excel files.')
    parser.add_argument('--input-dir', type=Path, default=None, help='Folder containing both Excel files')
    parser.add_argument('--output-dir', type=Path, default=None, help='Folder for figures and CSV results')
    parser.add_argument('--ef-file', default=EF_FILENAME, help='EF workbook filename (or full path)')
    parser.add_argument('--landmark-file', default=LANDMARK_FILENAME, help='Landmark workbook filename (or full path)')
    args = parser.parse_args()

    SCRIPT_DIR = Path(__file__).resolve().parent
    DATA = (args.input_dir if args.input_dir is not None else Path(INPUT_DIR) if INPUT_DIR else SCRIPT_DIR).expanduser().resolve()
    ROOT = (args.output_dir if args.output_dir is not None else Path(OUTPUT_DIR) if OUTPUT_DIR else SCRIPT_DIR).expanduser().resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    EF_FILE = Path(args.ef_file)
    LANDMARK_FILE = Path(args.landmark_file)
    if not EF_FILE.is_absolute():
        EF_FILE = DATA / EF_FILE
    if not LANDMARK_FILE.is_absolute():
        LANDMARK_FILE = DATA / LANDMARK_FILE
    for required in (EF_FILE, LANDMARK_FILE):
        if not required.is_file():
            parser.error(f'Input file not found: {required}')
    print(f'Input folder: {DATA}\nOutput folder: {ROOT}')
    # ===========================================================
    PIXEL_Z_UM=0.15
    COLORS=['#d8c3e2','#b8d9e8','#b7d9c9']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':1.0,'pdf.fonttype':42,'svg.fonttype':'none'})

    def save(fig,stem):
        for ext in ['png','svg','pdf']:
            fig.savefig(ROOT/f'{stem}.{ext}',dpi=400,bbox_inches='tight',facecolor='white')
        plt.close(fig)

    def style(ax):
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='both',direction='out',width=1,length=4)
        ax.grid(False)

    def box_dots(ax,arrays,labels,ylabel,annotation=None):
        positions=np.arange(1,len(arrays)+1)
        for k,(vals,color) in enumerate(zip(arrays,COLORS)):
            vals=np.asarray(vals,dtype=float)
            ax.boxplot([vals],positions=[positions[k]],widths=.48,patch_artist=True,showfliers=False,
                whis=(0,100),boxprops={'facecolor':color,'edgecolor':'#777777','linewidth':1.1},
                medianprops={'color':'#202020','linewidth':1.7},
                whiskerprops={'color':'#666666','linewidth':1.1},
                capprops={'color':'#666666','linewidth':1.1})
            offsets=np.linspace(-.095,.095,len(vals))
            ax.scatter(positions[k]+offsets,vals,s=27,color='#36444c',edgecolors='white',linewidths=.35,zorder=5)
        ax.set_xticks(positions,labels)
        ax.set_ylabel(ylabel)
        ax.set_xlim(.45,len(arrays)+.55)
        if annotation:ax.text(.99,.99,annotation,transform=ax.transAxes,ha='right',va='top',fontsize=8,color='#555555')
        style(ax)

    metrics=pd.read_excel(EF_FILE)
    metrics['sample']=metrics['sample'].astype(str).str.strip()
    metrics=metrics.sort_values('sample')
    landmarks=pd.read_excel(LANDMARK_FILE,sheet_name='Landmarks')
    landmarks['Sample_ID']=landmarks['Sample_ID'].astype(str).str.strip()
    metric_by_sample=metrics.set_index('sample', verify_integrity=True)
    if set(metrics['sample']) != set(landmarks['Sample_ID']):
        raise ValueError('Sample IDs differ between metrics and landmark workbooks.')

    # EF: one matched observation per sample in each direction
    EF_LABELS=['EFx','EFy','EFz']
    ef_data=[metrics[c].to_numpy(dtype=float) for c in EF_LABELS]
    fig,ax=plt.subplots(figsize=(3.55,3.85))
    box_dots(ax,ef_data,EF_LABELS,'Expansion factor (×)',f'n = {len(metrics)} matched cells')
    fig.tight_layout();save(fig,'Fig1_EF_boxplot')

    # Repeated-measures ANOVA; classical Tukey HSD is not appropriate for paired samples.
    long=metrics.melt(id_vars='sample',value_vars=EF_LABELS,var_name='direction',value_name='EF')
    try:
        anova=AnovaRM(long,'EF','sample',within=['direction']).fit()
        anova.anova_table.to_csv(ROOT/'EF_repeated_measures_ANOVA.csv')
        print('Repeated-measures ANOVA:',anova.anova_table)
    except Exception as ex:print('ANOVA unavailable:',ex)
    # Exploratory paired comparisons; Holm-adjusted Wilcoxon p-values
    comparisons=[]
    for a,b in itertools.combinations(EF_LABELS,2):
        p=stats.wilcoxon(metrics[a],metrics[b],zero_method='wilcox',alternative='two-sided').pvalue
        comparisons.append({'comparison':f'{a} vs {b}','paired_Wilcoxon_p':p})
    cp=pd.DataFrame(comparisons)
    cp['Holm_adjusted_p']=multipletests(cp['paired_Wilcoxon_p'],method='holm')[1]
    cp.to_csv(ROOT/'EF_paired_comparisons.csv',index=False)

    # 4 landmark-associated RMS values per sample, computed from the 3 pairwise errors
    # that involve each landmark. These dots share pairs and are not independent replicates.
    rows=[];pairs_out=[];checks=[]
    for sample,g in landmarks.groupby('Sample_ID',sort=True):
        if sample not in metric_by_sample.index:
            continue
        if len(g) != 4:
            raise ValueError(f"{sample}: expected four landmarks")
        g=g.sort_values('Landmark_ID').reset_index(drop=True)
        pre=g[['Pre_X','Pre_Y','Pre_Z']].to_numpy(dtype=float)
        post=g[['Post_X','Post_Y','Post_Z']].to_numpy(dtype=float)
        pre[:,2]*=PIXEL_Z_UM;post[:,2]*=PIXEL_Z_UM
        ef=float(metric_by_sample.loc[sample, EF_LABELS].mean())
        if not np.isfinite(ef) or ef <= 0:
            raise ValueError(f'{sample}: invalid reference expansion factor')
        errors_by_landmark={i:[] for i in range(len(g))}
        for i,j in itertools.combinations(range(len(g)),2):
            dpre=np.linalg.norm(pre[i]-pre[j]);dpost=np.linalg.norm(post[i]-post[j])
            if dpre <= 0 or not np.isfinite(dpre + dpost):
                raise ValueError(f"{sample}: invalid landmark pair distance")
            error_pct=100*(dpost/(ef*dpre)-1)
            errors_by_landmark[i].append(error_pct);errors_by_landmark[j].append(error_pct)
            pairs_out.append({'sample':sample,'landmark_i':g.loc[i,'Landmark_ID'],'landmark_j':g.loc[j,'Landmark_ID'],'pre_distance_um':dpre,'post_distance_um':dpost,'signed_relative_error_pct':error_pct})
        for i,errs in errors_by_landmark.items():
            rows.append({'sample':sample,'landmark':g.loc[i,'Landmark_ID'],'n_pairs_for_landmark':len(errs),'landmark_RMS_pct':np.sqrt(np.mean(np.square(errs)))})
        observed=np.sqrt(np.mean(np.square([p['signed_relative_error_pct'] for p in pairs_out if p['sample']==sample])))
        expected=float(metric_by_sample.loc[sample,'reviewer_RMS_relative_pct'])
        checks.append({'sample':sample,'recomputed_sample_RMS_pct':observed,'reported_sample_RMS_pct':expected,'difference_pct_points':observed-expected})

    per_lm=pd.DataFrame(rows);per_lm.to_csv(ROOT/'per_landmark_RMS.csv',index=False)
    pd.DataFrame(pairs_out).to_csv(ROOT/'pairwise_landmark_errors.csv',index=False)
    pd.DataFrame(checks).to_csv(ROOT/'RMS_validation_against_original.csv',index=False)
    print('RMS consistency check:',pd.DataFrame(checks).to_string(index=False))

    rms_groups=[per_lm.loc[per_lm['sample']==s,'landmark_RMS_pct'].to_numpy() for s in metrics['sample']]
    fig,ax=plt.subplots(figsize=(3.55,3.85))
    box_dots(ax,rms_groups,metrics['sample'].tolist(),'Landmark residual distortion (%)',f'n = {len(rms_groups[0])} landmarks/cell')
    ax.set_ylim(bottom=0)
    fig.tight_layout();save(fig,'Fig2_Landmark_RMS_boxplot')
    summary=per_lm.groupby('sample')['landmark_RMS_pct'].agg(['count','mean','std','median','min','max'])
    summary.to_csv(ROOT/'RMS_landmark_summary.csv')
    print('Landmark RMS:',summary)

    # Optional independent sample-level validation plot
    fig,ax=plt.subplots(figsize=(3.55,3.85))
    vals=metrics['reviewer_RMS_relative_pct'].to_numpy(float)
    ax.bar(np.arange(len(vals)),vals,color=COLORS,edgecolor='#777777',width=.58)
    ax.scatter(np.arange(len(vals)),vals,s=35,color='#36444c',zorder=3)
    ax.set_xticks(np.arange(len(vals)),metrics['sample'].tolist())
    ax.set_ylabel('Sample-level RMS distortion (%)');ax.set_ylim(bottom=0)
    style(ax);fig.tight_layout();save(fig,'Fig3_Sample_RMS_validation')


if __name__ == "__main__":
    main()
