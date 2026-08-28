# %% IMPORTS & SETUP
import os
import sys
import warnings
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler

warnings.simplefilter(action='ignore', category=FutureWarning)

# %% CONFIGURATION & CONSTANTS

# --- INDEPENDENT OUTPUT SWITCHES ---
SAVE_LOGS = False     # Controls the .txt logs for tests & multivariable models
SAVE_FIGURES = False   # Controls the .pdf plots
SAVE_TABLES = False   # Controls the .md abstract tables
# -----------------------------------

DATA_MOTOR_NIGHTS = "data/COHORT_motor_features_19062026.csv"
BF_DATABASE = "data/alicia__20260506_113852.csv"
LOG_DIR = "results"
FIG_DIR = "results/figures"
RUN_DATE = datetime.now().strftime("%Y-%m-%d")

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

# Create output directories if needed
if SAVE_LOGS or SAVE_TABLES:
    os.makedirs(LOG_DIR, exist_ok=True)
if SAVE_FIGURES:
    os.makedirs(FIG_DIR, exist_ok=True)

# %% HELPER FUNCTIONS & CLASSES
class DualLogger:
    """Context manager to duplicate stdout to both terminal and a log file."""
    def __init__(self, filename):
        self.filename = filename
        self.terminal = sys.stdout
        self.log = None

    def __enter__(self):
        if SAVE_LOGS:
            self.log = open(self.filename, "w", encoding='utf-8')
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
    """Returns a dictionary of standard descriptive statistics."""
    x = pd.Series(x).dropna()
    return {
        'n': len(x),
        'mean': np.mean(x),
        'sd': np.std(x, ddof=1),
        'median': np.median(x),
        'q1': np.percentile(x, 25),
        'q3': np.percentile(x, 75),
        'min': np.min(x),
        'max': np.max(x)
    }

def format_median_iqr(x):
    s = descriptive_stats(x)
    return f"{s['median']:.2f} [{s['q1']:.2f}-{s['q3']:.2f}]"

def rank_biserial(U, n1, n2):
    return 1 - (2 * U) / (n1 * n2)

def format_p_val(p):
    return "< .001" if p < 0.001 else f"= {p:.3f}"

# %% DATA LOADING & CLEANING
print("Loading and merging datasets...")
df_motor_nights = pd.read_csv(DATA_MOTOR_NIGHTS, sep=';')
df_database = pd.read_csv(BF_DATABASE)

# Subject-level aggregation
agg_dict = {feature: 'mean' for feature in CORE_FEATURES}
agg_dict['diagnosis'] = 'first'
df_motor_patient = df_motor_nights.groupby('uid').agg(agg_dict).reset_index()

# Filter database
df_database_filtered = df_database.copy()
df_database_filtered['Visit'] = df_database_filtered['Visit'].astype(str)
df_database_filtered['excluded'] = pd.to_numeric(df_database_filtered['excluded'], errors='coerce').fillna(0)

valid_visits = ['0', '0.0']
df_database_filtered = df_database_filtered[
    (df_database_filtered['Visit'].isin(valid_visits)) & 
    (df_database_filtered['excluded'] != 1) &
    (df_database_filtered['CSF_SynucleinAlpha_RTQuIC'].notna()) & 
    (df_database_filtered['CSF_SynucleinAlpha_RTQuIC'] != 'Inconclusive')
]

df_database_filtered['asyn_binary'] = df_database_filtered['CSF_SynucleinAlpha_RTQuIC'].map({'POS': 1, 'NEG': 0})

# Merge and clean
df = pd.merge(df_motor_patient, df_database_filtered, on='uid', how='inner')
df = df.dropna(subset=['power_skew'])

# Prep variables
nights_df = df_motor_nights.groupby('uid').size().reset_index(name='total_nights')
if 'total_nights' in df.columns: 
    df = df.drop(columns=['total_nights'])
df = pd.merge(df, nights_df, on='uid', how='left')

rbdsq_cols = [col for col in df.columns if 'RBDSQ_' in col and 'total' not in col]
df['RBDSQ_total'] = df[rbdsq_cols].sum(axis=1)

df['gender_binary'] = pd.to_numeric(df['gender_baseline_variable'], errors='coerce')
df['subject_combined_clinical_status'] = np.where(
    df['diagnosis'] == 'Control', 
    'Control', 
    'Combined Clinical Cohort (iRBD + PD)'
)

# %% 1. COHORT DESCRIPTIVES
with DualLogger(f"{LOG_DIR}/01_cohort_descriptives_{RUN_DATE}.txt"):
    print("\n" + "="*80)
    print("DEMOGRAPHICS & CLINICAL DESCRIPTIONS")
    print(f"VARIABLES: {CONTINUOUS_VARS} + Gender, Handedness, Wrist")
    print("="*80)

    print(
        f"Total N={len(df)} | "
        f"Control={sum(df['diagnosis']=='Control')} | "
        f"iRBD={sum(df['diagnosis']=='iRBD')} | "
        f"PD={sum(df['diagnosis']=='PD')}\n"
        f"RT-QuIC POS={df['asyn_binary'].sum()} | "
        f"NEG={len(df)-df['asyn_binary'].sum()}"
    )

    # Continuous Variables
    for var in CONTINUOUS_VARS:
        if var not in df.columns: continue
        print(f"\n--- {var.upper()} ---")
        
        vals_all = df[var].dropna()
        if len(vals_all) > 0:
            s_all = descriptive_stats(vals_all)
            print(f"ALL: n={s_all['n']} | Mean±SD={s_all['mean']:.2f}±{s_all['sd']:.2f} | "
                  f"Median[IQR]={s_all['median']:.2f} [{s_all['q1']:.2f}-{s_all['q3']:.2f}]")

        groups = {dx: df[df['diagnosis'] == dx][var].dropna() for dx in ['Control','iRBD','PD']}
        for dx, vals in groups.items():
            if len(vals) > 0:
                s = descriptive_stats(vals)
                print(f"{dx}: n={s['n']} | Median[IQR]={s['median']:.2f} [{s['q1']:.2f}-{s['q3']:.2f}]")

        if min(len(v) for v in groups.values()) > 0:
            H, p = stats.kruskal(groups['Control'], groups['iRBD'], groups['PD'])
            print(f"Kruskal-Wallis: H={H:.3f}, p {format_p_val(p)}")

            if p < 0.05:
                for g1, g2 in combinations(['Control', 'iRBD', 'PD'], 2):
                    U, p_post = stats.mannwhitneyu(groups[g1], groups[g2], alternative='two-sided')
                    rbc = rank_biserial(U, len(groups[g1]), len(groups[g2]))
                    print(f"  > {g1} vs {g2}: U={U:.1f}, p={p_post:.4f}, RBC={rbc:.3f}")

    # Categorical Variables
    for col, mapping in CAT_CONFIGS.items():
        if col not in df.columns: continue
        print(f"\n--- {col.upper()} ---")
        
        n_all = df[col].notna().sum()
        if n_all > 0:
            counts_all = [f"{name}={sum(df[col] == val)} ({100*sum(df[col] == val)/n_all:.1f}%)" for val, name in mapping.items()]
            print(f"ALL: " + ", ".join(counts_all))

        for dx in ['Control', 'iRBD', 'PD']:
            subset = df[df['diagnosis'] == dx]
            n_sub = subset[col].notna().sum()
            if n_sub > 0:
                counts_sub = [f"{name}={sum(subset[col] == val)} ({100*sum(subset[col] == val)/n_sub:.1f}%)" for val, name in mapping.items()]
                print(f"{dx}: " + ", ".join(counts_sub))

        cat_table = pd.crosstab(df['diagnosis'], df[col])
        if not cat_table.empty and cat_table.shape[1] > 1 and cat_table.shape[0] > 1:
            chi2, p, _, _ = stats.chi2_contingency(cat_table)
            print(f"Chi-square: X²={chi2:.3f}, p {format_p_val(p)}")

# %% 2. MOTOR FEATURES VS GROUP
with DualLogger(f"{LOG_DIR}/02_motor_features_vs_clinical_group_{RUN_DATE}.txt"):
    print("\n" + "="*80 + "\nMOTOR FEATURES VS CLINICAL GROUP\n" + "="*80)

    for feature in CORE_FEATURES:
        print(f"\n--- {feature.upper()} ---")
        patients = df[df['subject_combined_clinical_status'] == 'Combined Clinical Cohort (iRBD + PD)'][feature].dropna()
        controls = df[df['diagnosis'] == 'Control'][feature].dropna()
        
        print(f"  Combined Patients: n={len(patients)}, Median[IQR]={format_median_iqr(patients)}")
        print(f"  Control: n={len(controls)}, Median[IQR]={format_median_iqr(controls)}")
        
        U, p_pool = stats.mannwhitneyu(controls, patients, alternative='two-sided')
        rbc_pool = rank_biserial(U, len(controls), len(patients))
        print(f"  Mann-Whitney U: U={U:.1f}, p={p_pool:.4f}, RBC={rbc_pool:.3f}")

# %% 3. RBDSQ CORRELATIONS
with DualLogger(f"{LOG_DIR}/03_RBDSQ_correlations_{RUN_DATE}.txt"):
    print("\n" + "="*80 + "\nCLINICAL CORRELATIONS (Combined iRBD PD Cohort)\n" + "="*80)

    df_patients = df[df['subject_combined_clinical_status'] == 'Combined Clinical Cohort (iRBD + PD)'].copy()

    for feature in CORE_FEATURES:
        clean_df = df_patients.dropna(subset=[feature, 'RBDSQ_total'])
        if len(clean_df) >= 6:
            rho, p = stats.spearmanr(clean_df[feature], clean_df['RBDSQ_total'])
            print(f"{feature}: N={len(clean_df)}, rho={rho:.3f}, p={p:.4f}")

# %% 4. UNIVARIATE ASYN STATUS
with DualLogger(f"{LOG_DIR}/04_univariate_asyn_{RUN_DATE}.txt"):
    print("\n" + "="*80 + "\nUNIVARIATE ASYN STATUS\n" + "="*80)

    for feature in CORE_FEATURES:
        pos = df[df['asyn_binary'] == 1][feature].dropna()
        neg = df[df['asyn_binary'] == 0][feature].dropna()

        U, p = stats.mannwhitneyu(pos, neg, alternative='two-sided')
        rbc = rank_biserial(U, len(pos), len(neg))

        print(f"\n--- {feature.upper()} ---")
        print(f"POS: n={len(pos)}, {format_median_iqr(pos)}")
        print(f"NEG: n={len(neg)}, {format_median_iqr(neg)}")
        print(f"U={U:.1f}, p={p:.4f}, RBC={rbc:.3f}")

# %% 5. LASSO & LOGISTIC REGRESSION
with DualLogger(f"{LOG_DIR}/05_multivariable_model_{RUN_DATE}.txt"):
    print("\n" + "="*80 + "\nMULTIVARIATE PREDICTION\n" + "="*80)

    predictors = CORE_FEATURES + ['age', 'gender_binary']
    df_lasso = df.dropna(subset=predictors + ['asyn_binary']).copy()

    X = df_lasso[predictors]
    y = df_lasso['asyn_binary']

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    lasso_model = LogisticRegressionCV(Cs=20, cv=5, penalty='l1', solver='liblinear', random_state=42)
    lasso_model.fit(X_scaled, y)

    lasso_coefs = pd.Series(lasso_model.coef_[0], index=predictors)
    print("LASSO COEFFICIENTS:")
    print(lasso_coefs.sort_values(key=np.abs, ascending=False))

    surviving_features = [feat for feat, coef in zip(predictors, lasso_model.coef_[0]) if coef != 0]
    print(f"\nFeatures selected by LASSO: {surviving_features}")

    X_survivors = sm.add_constant(X_scaled[surviving_features])
    final_logit = sm.Logit(y.reset_index(drop=True), X_survivors).fit(disp=0)

    params = final_logit.params
    conf_or = np.exp(final_logit.conf_int())
    conf_or.columns = ['2.5%', '97.5%']
    odds_ratios = np.exp(params)
    p_vals = final_logit.pvalues

    print("\nFinal Model Odds Ratios (Per 1 SD change):")
    for feature in surviving_features:
        print(f"  {feature}: OR = {odds_ratios[feature]:5.2f} "
              f"(95% CI: {conf_or.loc[feature, '2.5%']:4.2f}-{conf_or.loc[feature, '97.5%']:4.2f}), "
              f"p = {p_vals[feature]:.4f}")

    # Generate ROC Curve metrics for plotting later
    y_pred_prob = final_logit.predict(X_survivors)
    fpr, tpr, _ = roc_curve(y, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    print(f"\nFinal Model AUC: {roc_auc:.3f}")

# %% 6. OUT-OF-SAMPLE VALIDATION (LOOCV)
with DualLogger(f"{LOG_DIR}/06_LOOCV_model_{RUN_DATE}.txt"):
    print("\n" + "="*80 + "\nOUT-OF-SAMPLE VALIDATION (LOOCV)\n" + "="*80)

    loocv_model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    X_loocv = X_scaled[surviving_features]

    loo = LeaveOneOut()
    loocv_probs = cross_val_predict(loocv_model, X_loocv, y, cv=loo, method='predict_proba')[:, 1]

    # Generate LOOCV ROC metrics for plotting later
    fpr_cv, tpr_cv, _ = roc_curve(y, loocv_probs)
    loocv_auc = auc(fpr_cv, tpr_cv)

    print(f"Features utilized: {list(surviving_features)}")
    print(f"LOOCV (Out-of-Sample) AUC: {loocv_auc:.3f}")

# %% 7. COMBINE LOG FILES
if SAVE_LOGS:
    print("\n" + "="*80 + "\nCOMBINING LOG FILES\n" + "="*80)

    combined_filename = f"analyses_combined_{RUN_DATE}.txt"
    combined_log_path = os.path.join(LOG_DIR, combined_filename)

    log_files = sorted([f for f in os.listdir(LOG_DIR) if f.endswith('.txt') and not f.startswith("analyses_combined")])

    with open(combined_log_path, 'w', encoding='utf-8') as outfile:
        outfile.write(f"SUMMARY LOG FILE: COMBINED ANALYSES (Run Date: {RUN_DATE})\n")
        outfile.write("="*80 + "\n\n")
        
        for fname in log_files:
            with open(os.path.join(LOG_DIR, fname), 'r', encoding='utf-8') as infile:
                outfile.write(f"\n{'='*80}\n--- SOURCE: {fname.upper()} ---\n{'='*80}\n\n")
                outfile.write(infile.read())
                outfile.write("\n\n")

    print(f"Successfully combined {len(log_files)} log files into:\n{combined_log_path}")

# %% 8. VISUALIZATIONS SETUP
# Run this cell once to load the styling and helper functions
sns.set_theme(style="white", font_scale=1.1)

asyn_colors = ['#7A7A7A', '#5CB85C'] 

def style_boxplot_axes(ax):
    """Helper function to cleanly style the boxplot panels"""
    ax.yaxis.grid(True, color='#EFEFEF', linewidth=1.5, zorder=0)
    ax.xaxis.grid(False) 
    sns.despine(ax=ax, top=True, right=True)
    ax.spines['left'].set_linewidth(2.5)
    ax.spines['left'].set_color('#D3D3D3')
    ax.spines['bottom'].set_linewidth(2.5)
    ax.spines['bottom'].set_color('#D3D3D3')
    ax.tick_params(axis='x', length=0, pad=10)
    ax.tick_params(axis='y', color='#D3D3D3', width=2.5, length=5)

def save_fig_element(fig, filename):
    if SAVE_FIGURES:
        fig_path = os.path.join(FIG_DIR, filename)
        fig.savefig(fig_path, format='pdf', dpi=300, bbox_inches='tight')
        print(f"Saved: {fig_path}")

def plot_asyn_boxplot(df, feature, ylabel, title, filename):
    """Reusable plotting helper to generate clean, identical boxplots."""
    neg = df[df['asyn_binary'] == 0][feature].dropna()
    pos = df[df['asyn_binary'] == 1][feature].dropna()
    
    try:
        u_stat, p_val = stats.mannwhitneyu(neg, pos, alternative='two-sided')
    except ValueError:
        u_stat, p_val = 0, 1.0

    fig, ax = plt.subplots(figsize=(4.5, 6))
    
    # Layer 1: Background boxplot
    sns.boxplot(
        x='asyn_binary', y=feature, data=df, order=[0, 1], palette=asyn_colors, 
        showfliers=False, width=0.4, linewidth=3, ax=ax, zorder=1, fill=False
    )
    # Layer 2: Foreground stripplot
    sns.stripplot(
        x='asyn_binary', y=feature, data=df, hue='asyn_binary', legend=False,
        order=[0, 1], palette=asyn_colors, alpha=1, size=4.5, 
        linewidth=1, edgecolor='gray', jitter=0.1, ax=ax, zorder=5
    )

    style_boxplot_axes(ax)
    fig.suptitle(title, fontweight='bold', fontsize=12, y=0.98)
    ax.set_title(f'U = {u_stat:.0f}, p {format_p_val(p_val)}', fontsize=11, pad=10)
    ax.set_xlabel('') 
    ax.set_ylabel(ylabel) 
    ax.set_xticklabels(['α-Syn-', 'α-Syn+'])

    plt.tight_layout()
    save_fig_element(fig, filename)
    plt.show()

print("Visualization environment setup complete.")

# %% 8A. TABLE 1: Cross-Sectional Differences
# =========================================================
fig_t1, ax_t1 = plt.subplots(figsize=(12, 3.5))
ax_t1.axis('off')

t1_data = [
    ["Spatial complexity variance", "Local: Measure of predictability variance across individual 3D movement bouts", ".001", ".673"],
    ["Mean initial movement magnitude", "Local: Measure of average starting kinetic force across individual movement bouts", ".008", "-.556"],
    ["Median bout duration", "Local: Measure of median time duration across individual movement bouts", ".009", "-.552"],
    ["Movement intensity distribution", "Global: Measure of activity intensity skewness across the whole-night profile", ".011", ".531"],
    ["Peak variability within bouts", "Local: Measure of internal intensity dispersion across individual movement bouts", ".051", ".410"]
]
t1_cols = ["Feature", "Feature Level & Description", "p", "RBC"]

table1 = ax_t1.table(
    cellText=t1_data, colLabels=t1_cols, loc='center', cellLoc='center', edges='horizontal',
    colWidths=[0.25, 0.55, 0.08, 0.12]
)

table1.auto_set_font_size(False)
table1.set_fontsize(10.5)
table1.scale(1, 1.7)

for (row, col), cell in table1.get_celld().items():
    cell.set_edgecolor('#D3D3D3')
    if col in [0, 1]:
        cell.set_text_props(ha='left')
    if row == 0:
        cell.set_text_props(weight='bold')
        cell.set_edgecolor('black')

ax_t1.set_title("A. Differences in Motor Features (iRBD/PD vs. HCs)", fontweight='bold', fontsize=12, pad=10, loc='left')

plt.tight_layout()
save_fig_element(fig_t1, 'Figure_1_A.pdf')
plt.show()


# %% 8B. GLOBAL FEATURE BOXPLOT
# =========================================================
plot_asyn_boxplot(
    df=df, feature='power_skew', ylabel='Movement Intensity Distribution',
    title='B. Global: Movement Intensity Distribution', filename='Figure_1_B.pdf'
)


# %% 8C. LOCAL FEATURE BOXPLOT
# =========================================================
plot_asyn_boxplot(
    df=df, feature='med_dur_sec', ylabel='Median Bout Duration (s)',
    title='C. Local: Median Bout Duration', filename='Figure_1_C.pdf'
)


# %% 8D. ROC ANALYSIS (Training vs. Validation)
# =========================================================
fig_c, ax2 = plt.subplots(figsize=(5.5, 5.5))

# Plot the models
ax2.plot(fpr, tpr, color='#5CB85C', lw=3, label=f'Training Model\n(AUC = {roc_auc:.2f})')
ax2.plot(fpr_cv, tpr_cv, color='#4C72B0', lw=2.5, linestyle='--', label=f'LOOCV Validation\n(AUC = {loocv_auc:.2f})')
ax2.plot([0, 1], [0, 1], color='gray', linestyle=':', lw=2, label='Chance')

ax2.set_xlim([-0.02, 1.0])
ax2.set_ylim([0, 1.05])
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('D. ROC Analysis (Training vs. Validation)', fontweight='bold', pad=10)
ax2.legend(loc='lower right')

# Grid and Spines
ax2.grid(True, axis='both', color='#EFEFEF', linewidth=1.5, zorder=0)
sns.despine(ax=ax2, top=True, right=True)
ax2.spines['left'].set_linewidth(2.5)
ax2.spines['left'].set_color('#D3D3D3')
ax2.spines['bottom'].set_linewidth(2.5)
ax2.spines['bottom'].set_color('#D3D3D3')

plt.tight_layout()
save_fig_element(fig_c, 'Figure_1_D_ROC.pdf')
plt.show()


# %% 8E. TABLE 2: Multivariable Classifiers
# =========================================================
fig_t2, ax3 = plt.subplots(figsize=(7, 2.5))
ax3.axis('off') 

t2_data = [
    ["Movement intensity", "2.61", "1.11 – 6.14", ".027"],
    ["Median bout duration", "0.39", "0.16 – 0.92", ".031"],
    ["Spatial complexity", "2.03", "0.93 – 4.43", ".075"],
    ["Age", "1.66", "0.89 – 3.13", ".114"]
]
t2_cols = ["Feature", "OR", "95% CI", "p"]

table2 = ax3.table(
    cellText=t2_data, colLabels=t2_cols, loc='center', cellLoc='center', edges='horizontal',
    colWidths=[0.35, 0.2, 0.3, 0.15]
)

table2.auto_set_font_size(False)
table2.set_fontsize(10.5)
table2.scale(1, 1.7) 

for (row, col), cell in table2.get_celld().items():
    cell.set_edgecolor('#D3D3D3') 
    if col == 0:
        cell.set_text_props(ha='left') 
    if row == 0:
        cell.set_text_props(weight='bold') 
        cell.set_edgecolor('black') 

ax3.set_title("E. Multivariable Classifiers of α-Synuclein", fontweight='bold', fontsize=12, pad=10, loc='left')

plt.tight_layout()
save_fig_element(fig_t2, 'Figure_1_E.pdf')
plt.show()


# %% 8F. DISTRIBUTION OF a-SYN STATUS
# =========================================================
# fig_dist, ax4 = plt.subplots(figsize=(9.5, 3.5))

# sns.countplot(
#     data=df, y='diagnosis', hue='asyn_binary', palette=asyn_colors, 
#     order=['Control', 'iRBD', 'PD'], ax=ax4, zorder=5
# )

# %%
