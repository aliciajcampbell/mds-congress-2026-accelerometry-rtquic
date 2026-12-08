# %% 
### PREPROCESSING 1. IMPORTS

import os
import sys
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from itertools import combinations
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
# from statsmodels.stats.multitest import multipletests
# from sklearn.pipeline import make_pipeline

warnings.simplefilter(action='ignore', category=FutureWarning)

# %% 
### PREPROCESSING 2. CONFIG PATHS AND OUTPUTS

DATA_MOTOR_NIGHTS = 'data/COHORT_motor_features_19062026.csv'
BF_DATABASE = 'data/alicia__20260506_113852.csv'

LOG_DIR = 'results'
FIG_DIR_ABSTRACT = 'results/figures/abstract'
FIG_DIR_PRESENTATION = 'results/figures/presentation'
DIR_OTHER = 'results/other'
RUN_DATE = datetime.now().strftime('%Y-%m-%d')

SAVE_LOGS = False     
SAVE_FIGURES = False  
SAVE_TABLES = False  

if SAVE_LOGS or SAVE_TABLES:
    os.makedirs(LOG_DIR, exist_ok=True)
if SAVE_FIGURES:
    for fig_dir in (FIG_DIR_ABSTRACT, FIG_DIR_PRESENTATION):
        os.makedirs(fig_dir, exist_ok=True)

# %% 
### PREPROCESSING 3. VARIABLES

CORE_FEATURES = [
    'power_skew', 
    'loc_first_min_mag_mean', 
    'peaks_per_sec_iqr', 
    'med_dur_sec', 
    'sp_entropy_std'
]

CONTINUOUS_VARS = ['age', 'total_nights', 'RBDSQ_total', 'hoen_and_yahr']

CAT_CONFIGS = {
    'gender_binary': {0: 'Men', 1: 'Women'},
    'handedness_baseline_variable': {1: 'Right-Handed', 2: 'Left-Handed', 3: 'Ambidextrous'},
    'wrist_worn': {1: 'Right-Wrist', 2: 'Left-Wrist'}
}

RTQUIC_MAP = {'POS': 1, 'NEG': 0}

CONTROL_LABEL = 'Control'
CLINICAL_LABEL = 'Combined Clinical Cohort (iRBD + PD)'
DX_ORDER = [CONTROL_LABEL, 'iRBD', 'PD']

MODEL_PREDICTORS = CORE_FEATURES + ['age', 'gender_binary']
LASSO_CS = 20
LASSO_CV_FOLDS = 5
RANDOM_STATE = 42

ALPHA = 0.05
MIN_N_CORR = 6

# %% 
### PREPROCESSING 4. FUNCTIONS

class DualLogger:
    """Mirror stdout to a log file when SAVE_LOGS is True."""

    def __init__(self, filename):
        self.filename = filename
        self.terminal = sys.stdout
        self.log = None

    def __enter__(self):
        if SAVE_LOGS:
            self.log = open(self.filename, 'w', encoding='utf-8')
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self.terminal
        if self.log:
            self.log.close()

    def write(self, message):
        self.terminal.write(message)
        if self.log:
            self.log.write(message)

    def flush(self):
        self.terminal.flush()
        if self.log:
            self.log.flush()

def descriptive_stats(x):
    x = pd.Series(x).dropna()
    return {
        'n': len(x),
        'mean': x.mean(),
        'sd': x.std(ddof=1),
        'median': x.median(),
        'q1': x.quantile(0.25),
        'q3': x.quantile(0.75),
        'min': x.min(),
        'max': x.max(),
    }

def format_median_iqr(x):
    s = descriptive_stats(x)
    return f"{s['median']:.2f} [{s['q1']:.2f}-{s['q3']:.2f}]"

def rank_biserial(U, n1, n2):
    return 1 - (2 * U) / (n1 * n2)

def format_p_val(p):
    return '< .001' if p < 0.001 else f'= {p:.3f}'.replace('0.', '.', 1)

def format_counts(x, mapping):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return 'no data'
    return ', '.join(
        f'{label}={(x == code).sum()} ({100 * (x == code).mean():.1f}%)'
        for code, label in mapping.items()
    )

def print_header(title):
    print('\n' + '=' * 80 + f'\n{title}\n' + '=' * 80)

# %% 
### PREPROCESSING 5. LOAD RAW DATA

df_motor_nights = pd.read_csv(DATA_MOTOR_NIGHTS, sep=';')
df_database = pd.read_csv(BF_DATABASE)

# %% 
### PREPROCESSING 6. PER-SUBJECT MOTOR DATA

# mean of each core feature across all nights per subject
df_motor_patient = (
    df_motor_nights.groupby('uid')[CORE_FEATURES]
    .mean()
    .reset_index()
)

# diagnosis and wrist worn must be constant across a subject's nights for 'first' to be valid
for col in ['diagnosis', 'wrist_worn']:
    n_unique = df_motor_nights.groupby('uid')[col].nunique()
    assert (n_unique <= 1).all(), f'Inconsistent {col} for: {n_unique[n_unique > 1].index.tolist()}'

motor_meta = (
    df_motor_nights.groupby('uid')
    .agg(
        diagnosis=('diagnosis', 'first'),
        wrist_worn=('wrist_worn', 'first'),
        total_nights=('diagnosis', 'size'),  # all recorded nights, incl. ones with missing features
    )
    .reset_index()
)
df_motor_patient = df_motor_patient.merge(motor_meta, on='uid', how='left', validate='one_to_one')

# %% 
### PREPROCESSING 7. DATA FILTERING

db = df_database.copy()
db['Visit'] = pd.to_numeric(db['Visit'], errors='coerce')
db['excluded'] = pd.to_numeric(db['excluded'], errors='coerce').fillna(0)  # missing = not excluded
db['rtquic_clean'] = db['CSF_SynucleinAlpha_RTQuIC'].astype(str).str.strip().str.upper()

print('Raw RT-QuIC values:\n', db['CSF_SynucleinAlpha_RTQuIC'].value_counts(dropna=False), '\n')

df_database_filtered = db.loc[
    (db['Visit'] == 0)
    & (db['excluded'] != 1)
    & (db['rtquic_clean'].isin(RTQUIC_MAP))
].copy()
df_database_filtered['asyn_binary'] = df_database_filtered['rtquic_clean'].map(RTQUIC_MAP)

df_database_filtered = df_database_filtered.drop(columns=['total_nights'], errors='ignore')
overlap = (set(df_motor_patient.columns) & set(df_database_filtered.columns)) - {'uid'}
assert not overlap, f'Columns present in both tables: {sorted(overlap)}'

# %% 
### PREPROCESSING 8. MERGE & FINAL SAMPLE DEFINITION

df = pd.merge(
    df_motor_patient, df_database_filtered,
    on='uid', how='inner', validate='one_to_one',
)

print(f'Subjects with motor data:        {len(df_motor_patient)}')
print(f'Subjects in filtered database:   {len(df_database_filtered)}')
print(f'Subjects after merge:            {len(df)}')

n_before = len(df)
df = df.dropna(subset=CORE_FEATURES)
print(f'Dropped {n_before - len(df)} subjects with missing core features (final N = {len(df)})')

# %% 
### PREPROCESSING 9. DERIVED VARIABLES

# RBDSQ total: sum of the 13 items (1-10, with item 6 split into 6.1-6.4)

# NOTE: missing items are counted as 0 (pandas .sum() skips NaN), as in the original analysis.
# 13 patients (9 iRBD, 4 PD) have 1-3 missing items, so their totals may be underestimated.

RBDSQ_ITEMS = [col for col in df.columns if 'RBDSQ_' in col and 'total' not in col]
print(f'RBDSQ items used ({len(RBDSQ_ITEMS)}): {RBDSQ_ITEMS}')
df['RBDSQ_total'] = df[RBDSQ_ITEMS].sum(axis=1)

# gender: confirm matches CAT_CONFIGS
df['gender_binary'] = pd.to_numeric(df['gender_baseline_variable'], errors='coerce')
unexpected = set(df['gender_binary'].dropna().unique()) - set(CAT_CONFIGS['gender_binary'])
assert not unexpected, f'Unexpected gender codes: {unexpected}'

# clinical grouping
assert df['diagnosis'].notna().all(), 'Missing diagnosis for some subjects'
unexpected_dx = set(df['diagnosis']) - set(DX_ORDER)
assert not unexpected_dx, f'Unexpected diagnosis labels: {unexpected_dx}'
print('Diagnosis counts:\n', df['diagnosis'].value_counts(), '\n')
df['subject_combined_clinical_status'] = np.where(
    df['diagnosis'] == CONTROL_LABEL,
    CONTROL_LABEL,
    CLINICAL_LABEL,
)

# %% 
### ANALYSES 1. COHORT DESCRIPTIVES

with DualLogger(f'{LOG_DIR}/01_cohort_descriptives_{RUN_DATE}.txt'):
    print_header('COHORT DESCRIPTIVES')

    dx_counts = df['diagnosis'].value_counts()
    asyn_counts = df['asyn_binary'].value_counts()
    print(f'Total N={len(df)} | ' + ' | '.join(f'{dx}={dx_counts.get(dx, 0)}' for dx in DX_ORDER))
    print(f'RT-QuIC POS={asyn_counts.get(1, 0)} | NEG={asyn_counts.get(0, 0)}')

    # continuous variables: Kruskal-Wallis, Mann-Whitney post-hoc
    print('Post-hoc RBC > 0: second group in each pair higher')
    for var in CONTINUOUS_VARS:
        if var not in df.columns:
            print(f'\nWARNING: {var} not in data, skipped')
            continue
        print(f'\n--- {var.upper()} ---')

        vals_all = df[var].dropna()
        if len(vals_all) > 0:
            print(f'ALL: n={len(vals_all)} | Mean±SD={vals_all.mean():.2f}±{vals_all.std():.2f} | '
                  f'Median[IQR]={format_median_iqr(vals_all)}')

        groups = {dx: df.loc[df['diagnosis'] == dx, var].dropna() for dx in DX_ORDER}
        for dx, vals in groups.items():
            if len(vals) > 0:
                print(f'{dx}: n={len(vals)} | Median[IQR]={format_median_iqr(vals)}')

        if min(len(v) for v in groups.values()) == 0:
            print('Kruskal-Wallis: skipped (at least one group has no data)')
            continue

        H, p = stats.kruskal(*groups.values())
        print(f'Kruskal-Wallis: H={H:.3f}, p {format_p_val(p)}')

        if p < ALPHA:
            for g1, g2 in combinations(DX_ORDER, 2):
                U, p_post = stats.mannwhitneyu(groups[g1], groups[g2], alternative='two-sided')
                rbc = rank_biserial(U, len(groups[g1]), len(groups[g2]))
                print(f'  > {g1} vs {g2}: U={U:.1f}, p {format_p_val(p_post)}, RBC={rbc:.3f}')

    # categorical variables: chi-square
    for col, mapping in CAT_CONFIGS.items():
        if col not in df.columns:
            print(f'\nWARNING: {col} not in data, skipped')
            continue
        print(f'\n--- {col.upper()} ---')

        print(f'ALL: {format_counts(df[col], mapping)}')
        for dx in DX_ORDER:
            vals = df.loc[df['diagnosis'] == dx, col]
            print(f'{dx}: {format_counts(vals, mapping)}')

        cat_table = pd.crosstab(df['diagnosis'], df[col])
        if cat_table.shape[0] > 1 and cat_table.shape[1] > 1:
            chi2, p, _, _ = stats.chi2_contingency(cat_table)
            print(f'Chi-square: X²={chi2:.3f}, p {format_p_val(p)}')

# %% 
### ANALYSES 2. MOTOR FEATURES CLINICAL COHORT VS CONTROLS

with DualLogger(f'{LOG_DIR}/02_motor_features_clinical_vs_control_{RUN_DATE}.txt'):
    print_header('MOTOR FEATURES CLINICAL COHORT VS CONTROLS (MANN-WHITNEY U)')
    print('RBC > 0: patients higher')

    is_patient = df['subject_combined_clinical_status'] == CLINICAL_LABEL
    rows_patients_vs_controls = [] 

    for feature in CORE_FEATURES:
        patients = df.loc[is_patient, feature]
        controls = df.loc[~is_patient, feature]

        U, p = stats.mannwhitneyu(controls, patients, alternative='two-sided')
        rbc = rank_biserial(U, len(controls), len(patients))

        print(f'\n--- {feature.upper()} ---')
        print(f'  Patients: n={len(patients)}, Median[IQR]={format_median_iqr(patients)}')
        print(f'  Controls: n={len(controls)}, Median[IQR]={format_median_iqr(controls)}')
        print(f'  U={U:.1f}, p {format_p_val(p)}, RBC={rbc:.3f}')

        rows_patients_vs_controls.append({'feature': feature, 'U': U, 'p': p, 'rbc': rbc})

    # results kept for abstract figure 1A and the presentation bar chart
    results_patients_vs_controls = pd.DataFrame(rows_patients_vs_controls).set_index('feature')

# %% 
### ANALYSES 3. MOTOR FEATURES VS RBD SYMPTOM BURDEN (RBDSQ TOTAL, CLINICAL COHORT ONLY)

with DualLogger(f'{LOG_DIR}/03_motor_features_vs_RBDSQ_{RUN_DATE}.txt'):
    print_header('MOTOR FEATURES VS RBDSQ TOTAL (CLINICAL COHORT ONLY, SPEARMAN)')

    df_rbdsq = df.loc[
        (df['subject_combined_clinical_status'] == CLINICAL_LABEL) & df['RBDSQ_total'].notna()
    ]
    print(f'N={len(df_rbdsq)} patients with complete RBDSQ')

    if len(df_rbdsq) < MIN_N_CORR:
        print(f'Skipped: N < {MIN_N_CORR}')
    else:
        for feature in CORE_FEATURES:
            rho, p = stats.spearmanr(df_rbdsq[feature], df_rbdsq['RBDSQ_total'])
            print(f'{feature}: rho={rho:.3f}, p {format_p_val(p)}')

# %%
### ANALYSES 4. MOTOR FEATURES SAA POS VS NEG

with DualLogger(f"{LOG_DIR}/04_motor_features_SAA_pos_vs_neg_{RUN_DATE}.txt"):
    print_header('MOTOR FEATURES: SAA POSITIVE VS NEGATIVE (MANN-WHITNEY U)')
    print('RBC > 0: RT-QuIC negative higher')

    is_pos = df['asyn_binary'] == 1

    for feature in CORE_FEATURES:
        pos = df.loc[is_pos, feature]
        neg = df.loc[~is_pos, feature]

        U, p = stats.mannwhitneyu(pos, neg, alternative='two-sided')
        rbc = rank_biserial(U, len(pos), len(neg))

        print(f'\n--- {feature.upper()} ---')
        print(f'  POS: n={len(pos)}, Median[IQR]={format_median_iqr(pos)}')
        print(f'  NEG: n={len(neg)}, Median[IQR]={format_median_iqr(neg)}')
        print(f'  U={U:.1f}, p {format_p_val(p)}, RBC={rbc:.3f}')

# %% 
### ANALYSES 5. PREDICTING SAA STATUS: LASSO SELECTION & LOGISTIC REGRESSION

with DualLogger(f'{LOG_DIR}/05_multivariable_model_{RUN_DATE}.txt'):
    print_header('PREDICTING SAA STATUS: LASSO SELECTION & LOGISTIC REGRESSION')

    df_model = df.dropna(subset=MODEL_PREDICTORS)
    print(f'Model sample: N={len(df_model)} (POS={int(df_model["asyn_binary"].sum())}, '
          f'NEG={int((df_model["asyn_binary"] == 0).sum())}); '
          f'{len(df) - len(df_model)} dropped for missing predictors')

    X = df_model[MODEL_PREDICTORS]
    y = df_model['asyn_binary']
    X_scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)

    # LASSO (L1) with CV-selected penalty
    lasso_model = LogisticRegressionCV(
        Cs=LASSO_CS, cv=LASSO_CV_FOLDS, penalty='l1',
        solver='liblinear', random_state=RANDOM_STATE,
    )
    lasso_model.fit(X_scaled, y)

    lasso_coefs = pd.Series(lasso_model.coef_[0], index=MODEL_PREDICTORS)
    print('\nLASSO coefficients (standardised):')
    print(lasso_coefs.sort_values(key=np.abs, ascending=False).round(3).to_string())

    surviving_features = lasso_coefs.index[lasso_coefs != 0].tolist()
    print(f'\nFeatures selected by LASSO: {surviving_features}')
    assert surviving_features, 'LASSO selected no features; final model and LOOCV cannot be fitted'

    # unpenalised logistic regression on selected features
    X_final = sm.add_constant(X_scaled[surviving_features])
    final_logit = sm.Logit(y, X_final).fit(disp=0)

    odds_ratios = np.exp(final_logit.params)
    conf_or = np.exp(final_logit.conf_int())

    print('\nFinal model odds ratios (per 1 SD change):')
    for feature in surviving_features:
        lo, hi = conf_or.loc[feature]
        print(f'  {feature}: OR={odds_ratios[feature]:.2f} (95% CI {lo:.2f}-{hi:.2f}), '
              f'p {format_p_val(final_logit.pvalues[feature])}')

    # results kept for abstract figure 1E and the presentation forest plot
    results_final_model = pd.DataFrame({
        'OR': odds_ratios,
        'ci_low': conf_or[0],
        'ci_high': conf_or[1],
        'p': final_logit.pvalues,
    }).loc[surviving_features]

    # Multivariable (in-sample) ROC, kept for plotting
    y_pred_prob = final_logit.predict(X_final)
    fpr, tpr, _ = roc_curve(y, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    print(f'\nMultivariable (in-sample) AUC: {roc_auc:.3f}')

# %% 
# ANALYSES 6. OUT-OF-SAMPLE VALIDATION: LEAVE-ONE-OUT CROSS-VALIDATION

with DualLogger(f'{LOG_DIR}/06_LOOCV_model_{RUN_DATE}.txt'):
    print_header('OUT-OF-SAMPLE VALIDATION (LOOCV)')

    # unpenalised logistic regression on the LASSO-selected features, refit in each fold
    loocv_model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    loocv_probs = cross_val_predict(
        loocv_model, X_scaled[surviving_features], y, cv=LeaveOneOut(), method='predict_proba'
    )[:, 1]

    # LOOCV ROC, kept for plotting
    fpr_cv, tpr_cv, _ = roc_curve(y, loocv_probs)
    loocv_auc = auc(fpr_cv, tpr_cv)

    print(f'Features utilized: {surviving_features}')
    print(f'LOOCV (out-of-sample) AUC: {loocv_auc:.3f}')

# %% 
# FIGURES 1. SETUP

# NOTE on feature labels:
# the labels in the published abstract (Figure 1) have been changed for clarity,
# so every figure and table now uses the same name for each feature:
#   sp_entropy_std          'Spectral complexity variance'      -> 'Spectral entropy (SD)'
#   loc_first_min_mag_mean  'Rhythmic consistency of movement'  -> 'Mean autocorrelation lag'
#   med_dur_sec             'Median bout duration'              -> 'Median duration (s)'
#   power_skew              'Movement intensity distribution'   -> 'Power skew'
#   peaks_per_sec_iqr       'Peak frequency variability'        -> 'Peaks per second (IQR)'
# the current labels are the ones already used in the MDS Congress 2026 presentation;
# only the abstract used the old labels.

sns.set_theme(style='white', font_scale=1.1)

# colours
GREY = '#7A7A7A'
GREEN = '#5CB85C'
BLUE = '#4C72B0'
GRID_COLOR = '#EFEFEF'
SPINE_COLOR = '#D3D3D3'
TEXT_COLOR = '#333333'
ASYN_COLORS = [GREY, GREEN]  # SAA negative, positive

# feature labels
FIG_LABELS = {
    'power_skew': 'Power skew',
    'loc_first_min_mag_mean': 'Mean autocorrelation lag',
    'peaks_per_sec_iqr': 'Peaks per second (IQR)',
    'med_dur_sec': 'Median duration (s)',
    'sp_entropy_std': 'Spectral entropy (SD)',
    'age': 'Age',
    'gender_binary': 'Gender',
}

# Figure 1A table: feature level & description, as in the published abstract
TABLE1_DESCRIPTIONS = {
    # NOTE: simplified; this is the SD of spectral entropy across bouts, not the variance of
    # movement frequencies (kept as in the abstract)
    'sp_entropy_std': 'Local: Variance of movement frequencies across bouts',
    'loc_first_min_mag_mean': 'Local: Rhythmicity and temporal regularity of bouts',
    'med_dur_sec': 'Local: Median time duration of movement bouts',
    # NOTE: 'Global' is incorrect; power_skew is a local feature like the others (kept as in the abstract)
    'power_skew': 'Global: Skewness of activity intensity across the night',
    # NOTE: simplified; peaks are counted within bouts, but the dispersion (IQR) of peak rate
    # (peaks per second) is taken across bouts (kept as in the abstract)
    'peaks_per_sec_iqr': 'Local: Dispersion of peak frequencies within bouts',
}

def style_axes(ax, grid='y', left_spine=True):
    if grid in ('y', 'both'):
        ax.yaxis.grid(True, color=GRID_COLOR, linewidth=1.5, zorder=0)
    if grid in ('x', 'both'):
        ax.xaxis.grid(True, color=GRID_COLOR, linewidth=1.5, zorder=0)
    sns.despine(ax=ax, top=True, right=True, left=not left_spine)
    for side in (['left', 'bottom'] if left_spine else ['bottom']):
        ax.spines[side].set_linewidth(2.5)
        ax.spines[side].set_color(SPINE_COLOR)

def style_boxplot_axes(ax):
    style_axes(ax, grid='y')
    ax.xaxis.grid(False)
    ax.tick_params(axis='x', length=0, pad=10)
    ax.tick_params(axis='y', color=SPINE_COLOR, width=2.5, length=5)

def draw_table(ax, rows, col_labels, col_widths, left_cols):
    ax.axis('off')
    table = ax.table(
        cellText=rows, colLabels=col_labels, loc='center', cellLoc='center',
        edges='horizontal', colWidths=col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    table.scale(1, 1.7)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(SPINE_COLOR)
        if col in left_cols:
            cell.set_text_props(ha='left')
        if row == 0:
            cell.set_text_props(weight='bold')
            cell.set_edgecolor('black')
    return table

def format_p_short(p):
    return format_p_val(p).replace('= ', '')

def p_to_stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'

def save_fig_element(fig, filename, fig_dir):
    if SAVE_FIGURES:
        fig_path = os.path.join(fig_dir, filename)
        fig.savefig(fig_path, format='pdf', dpi=300, bbox_inches='tight')
        print(f'Saved: {fig_path}')

def plot_asyn_boxplot(data, feature, ylabel, title, filename, fig_dir):
    neg = data.loc[data['asyn_binary'] == 0, feature]
    pos = data.loc[data['asyn_binary'] == 1, feature]

    # NOTE: NEG is passed first here, whereas
    # ANALYSES 4. section passes POS first. So the U printed on figures 1B and 1C in the abstract differs
    # from the U in the ANALYSES 4. section log: the two add up to n1*n2. the p-value is
    # identical.
    u_stat, p_val = stats.mannwhitneyu(neg, pos, alternative='two-sided')

    fig, ax = plt.subplots(figsize=(4.5, 6))

    sns.boxplot(
        x='asyn_binary', y=feature, data=data, order=[0, 1],
        hue='asyn_binary', hue_order=[0, 1], palette=ASYN_COLORS, legend=False,
        showfliers=False, width=0.4, linewidth=3, fill=False, ax=ax, zorder=1,
    )
    sns.stripplot(
        x='asyn_binary', y=feature, data=data, order=[0, 1],
        hue='asyn_binary', hue_order=[0, 1], palette=ASYN_COLORS, legend=False,
        alpha=1, size=4.5, linewidth=1, edgecolor='gray', jitter=0.1, ax=ax, zorder=5,
    )

    style_boxplot_axes(ax)
    fig.suptitle(title, fontweight='bold', fontsize=12, y=0.98)
    ax.set_title(f'U = {u_stat:.0f}, p {format_p_val(p_val)}', fontsize=11, pad=10)
    ax.set_xlabel('')
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['α-Syn-', 'α-Syn+'])
 
    plt.tight_layout()
    save_fig_element(fig, filename, fig_dir)
    plt.show()

def plot_rbdsq_correlation(data, feature, ylabel, filename, fig_dir):
    fig, ax = plt.subplots(figsize=(4.5, 5))

    sns.regplot(
        x='RBDSQ_total', y=feature, data=data, color=GREY,
        scatter_kws={'alpha': 0.7, 's': 55, 'edgecolors': 'white', 'linewidths': 1},
        line_kws={'color': 'black', 'linewidth': 2.5, 'linestyle': '--'},
        x_jitter=0.2, ax=ax,
    )

    style_boxplot_axes(ax)
    ax.xaxis.grid(True, color=GRID_COLOR, linewidth=1.5, zorder=0)
    ax.set_xlabel('RBDSQ (total)', labelpad=10, fontsize=13)
    ax.set_ylabel(ylabel, labelpad=10, fontsize=13)

    ## uncomment to annotate Spearman rho and p
    # rho, p = stats.spearmanr(data[feature], data['RBDSQ_total'])
    # ax.set_title(f'rho = {rho:.2f}, p {format_p_val(p)}', fontsize=11, pad=10)

    plt.tight_layout()
    save_fig_element(fig, filename, fig_dir)
    plt.show()

# %% 
# FIGURES 2. ABSTRACT FIGURE 1A: TABLE OF MOTOR FEATURE DIFFERENCES (CLINICAL VS CONTROLS)

# NOTE: differs from the published abstract in title and feature names.
# feature names now come from FIG_LABELS (see NOTE in FIGURES 1. SETUP for old -> new names).
# descriptions are as published, including three known inaccuracies (see notes in
# TABLE1_DESCRIPTIONS): 'Global' for power_skew, and simplified descriptions for
# sp_entropy_std and peaks_per_sec_iqr.

t1_results = results_patients_vs_controls.sort_values('p')
t1_rows = [
    [FIG_LABELS[feature], TABLE1_DESCRIPTIONS[feature],
     format_p_short(row['p']), f'{row["rbc"]:.3f}'.replace('0.', '.', 1)]
    for feature, row in t1_results.iterrows()
]

fig_t1, ax_t1 = plt.subplots(figsize=(12, 3.5))
draw_table(
    ax_t1, t1_rows,
    col_labels=['Feature', 'Feature Level & Description', 'p', 'RBC'],
    col_widths=[0.25, 0.55, 0.08, 0.12], left_cols=[0, 1],
)
ax_t1.set_title('A. Differences in Motor Features (iRBD/PD vs. HCs)',
                fontweight='bold', fontsize=12, pad=10, loc='left')

plt.tight_layout()
save_fig_element(fig_t1, 'Figure_1_A.pdf', FIG_DIR_ABSTRACT)
plt.show()

# %% 
# FIGURES 3. ABSTRACT FIGURE 1B: POWER SKEW BY SAA STATUS

# NOTE: differs from the published abstract in labels only.
# published title: 'B. Global: Movement Intensity Distribution';
# published y-axis label: 'Movement Intensity Distribution'. both now use 'Power skew'.

plot_asyn_boxplot(
    data=df, feature='power_skew', ylabel=FIG_LABELS['power_skew'],
    title='B. Power skew', filename='Figure_1_B.pdf', fig_dir=FIG_DIR_ABSTRACT,
)

# %% 
# FIGURES 4. ABSTRACT FIGURE 1C: MEDIAN BOUT DURATION BY SAA STATUS

# NOTE: differs from the published abstract in labels only.
# published title: 'C. Local: Median Bout Duration';
# published y-axis label: 'Median Bout Duration (s)'. both now use 'Median duration (s)'.

plot_asyn_boxplot(
    data=df, feature='med_dur_sec', ylabel=FIG_LABELS['med_dur_sec'],
    title='C. Median duration (s)', filename='Figure_1_C.pdf', fig_dir=FIG_DIR_ABSTRACT,
)

# %% 
# FIGURES 5. ABSTRACT FIGURE 1D: ROC CURVES (MULTIVARIABLE VS LOOCV)

fig_roc, ax_roc = plt.subplots(figsize=(5.5, 5.5))

ax_roc.plot(fpr, tpr, color=GREEN, lw=3, label=f'Multivariable Model\n(AUC = {roc_auc:.2f})')
ax_roc.plot(fpr_cv, tpr_cv, color=BLUE, lw=2.5, linestyle='--',
            label=f'LOOCV Validation\n(AUC = {loocv_auc:.2f})')
ax_roc.plot([0, 1], [0, 1], color='gray', linestyle=':', lw=2, label='Chance')

ax_roc.set_xlim([-0.02, 1.0])
ax_roc.set_ylim([0, 1.05])
ax_roc.set_xlabel('False Positive Rate')
ax_roc.set_ylabel('True Positive Rate')
ax_roc.set_title('D. Multivariable Model ROC Analysis)', fontweight='bold', pad=10)
ax_roc.legend(loc='lower right')
style_axes(ax_roc, grid='both')

plt.tight_layout()
save_fig_element(fig_roc, 'Figure_1_D_ROC.pdf', FIG_DIR_ABSTRACT)
plt.show()

# %% 
# FIGURES 6. ABSTRACT FIGURE 1E: TABLE OF MULTIVARIABLE MODEL ODDS RATIOS

# NOTE: differs from the published abstract in feature names only.
# Published names: 'Movement intensity distribution', 'Median bout duration',
# 'Spectral complexity variance', 'Age'; now taken from FIG_LABELS
# (see NOTE in FIGURES 1. SETUP).

t2_rows = [
    [FIG_LABELS[feature], f'{row["OR"]:.2f}',
     f'{row["ci_low"]:.2f} – {row["ci_high"]:.2f}', format_p_short(row['p'])]
    for feature, row in results_final_model.iterrows()
]

fig_t2, ax_t2 = plt.subplots(figsize=(7, 2.5))
draw_table(
    ax_t2, t2_rows,
    col_labels=['Feature', 'OR', '95% CI', 'p'],
    col_widths=[0.35, 0.2, 0.3, 0.15], left_cols=[0],
)
ax_t2.set_title('E. Multivariable Classifiers of α-Synuclein',
                fontweight='bold', fontsize=12, pad=10, loc='left')
 
plt.tight_layout()
save_fig_element(fig_t2, 'Figure_1_E.pdf', FIG_DIR_ABSTRACT)
plt.show()

# %% 
# FIGURES 7. PRESENTATION: SCATTER PLOTS OF MOTOR FEATURES VS RBDSQ (CLINICAL COHORT ONLY)

df_patients = df.loc[df['subject_combined_clinical_status'] == CLINICAL_LABEL]

plot_rbdsq_correlation(
    data=df_patients, feature='med_dur_sec', ylabel=FIG_LABELS['med_dur_sec'],
    filename='Presentation_scatter_duration.pdf', fig_dir=FIG_DIR_PRESENTATION,
)
plot_rbdsq_correlation(
    data=df_patients, feature='peaks_per_sec_iqr', ylabel=FIG_LABELS['peaks_per_sec_iqr'],
    filename='Presentation_scatter_peaks.pdf', fig_dir=FIG_DIR_PRESENTATION,
)

# %% 
# FIGURES 8. PRESENTATION: DIVERGING BAR CHART OF EFFECT SIZES (CLINICAL VS CONTROLS)

# NOTE: differs from the MDS Congress 2026 presentation in one significance marker.
# The presentation showed '***' for spectral entropy (SD), but its p = .0013, so by the
# legend (*** p < .001) it should be '**'.

df_div = results_patients_vs_controls.sort_values('rbc')
div_labels = df_div.index.map(FIG_LABELS)
div_stars = df_div['p'].map(p_to_stars)

fig_div, ax_div = plt.subplots(figsize=(8, 4.5))

bar_colors = [GREEN if r > 0 else BLUE for r in df_div['rbc']]
bars = ax_div.barh(div_labels, df_div['rbc'], color=bar_colors, height=0.55, zorder=3)
ax_div.axvline(0, color='black', linewidth=1.5, zorder=4)

style_axes(ax_div, grid='x', left_spine=False)
ax_div.tick_params(axis='y', length=0, labelsize=13)
ax_div.tick_params(axis='x', color=SPINE_COLOR, width=2.5, length=5)

ax_div.set_xlim(-0.85, 0.85)
ax_div.set_xlabel(r'Effect size ($r_{rb}$)', labelpad=10, fontsize=13)

offset = 0.03
for bar, stars, rbc in zip(bars, div_stars, df_div['rbc']):
    y_mid = bar.get_y() + bar.get_height() / 2
    x_text, ha = (rbc + offset, 'left') if rbc > 0 else (rbc - offset, 'right')
    ax_div.text(x_text, y_mid, stars, va='center', ha=ha,
                fontsize=16, fontweight='bold', color=TEXT_COLOR)

plt.tight_layout()
save_fig_element(fig_div, 'Presentation_effect_sizes.pdf', FIG_DIR_PRESENTATION)
plt.show()

# %% 
# FIGURES 9. PRESENTATION: FOREST PLOT OF MULTIVARIABLE ODDS RATIOS

df_forest = results_final_model.iloc[::-1]

fig_or, ax_or = plt.subplots(figsize=(6, 3))

ax_or.axvline(1.0, color='gray', linestyle='--', linewidth=1.5, zorder=1)

for i, (feature, row) in enumerate(df_forest.iterrows()):
    color = GREEN if (row['ci_low'] > 1.0 or row['ci_high'] < 1.0) else GREY
    ax_or.errorbar(
        row['OR'], i, xerr=[[row['OR'] - row['ci_low']], [row['ci_high'] - row['OR']]],
        fmt='o', color=color, ecolor=color, elinewidth=2.5, capsize=5,
        capthick=2.5, markersize=8, zorder=5,
    )
    p_row = row['p']
    p_label = f'p {format_p_val(p_row)}' if p_row < ALPHA else 'n.s.'
    ax_or.text(row['ci_high'] * 1.15, i, p_label, va='center', fontsize=13, color=TEXT_COLOR)

ax_or.set_yticks(range(len(df_forest)))
ax_or.set_yticklabels(df_forest.index.map(FIG_LABELS), fontsize=13)
ax_or.set_xlabel('Odds ratio (95% CI)', fontsize=13, labelpad=8)

ax_or.set_xscale('log')
ax_or.set_xticks([0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
ax_or.get_xaxis().set_major_formatter(plt.ScalarFormatter())

style_axes(ax_or, grid='x', left_spine=False)
ax_or.tick_params(axis='y', length=0)
ax_or.tick_params(axis='x', color=SPINE_COLOR, width=2.5, length=5, labelsize=10)

plt.tight_layout()
save_fig_element(fig_or, 'Presentation_forest.pdf', FIG_DIR_PRESENTATION)
plt.show()