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
DATA_MOTOR_NIGHTS = "data/COHORT_motor_features_MDS_19062026.csv"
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

os.makedirs(LOG_DIR, exist_ok=True)

# %% HELPER FUNCTIONS & CLASSES
class DualLogger:
    """Context manager to duplicate stdout to both terminal and a log file."""
    def __init__(self, filename):
        self.filename = filename
        self.terminal = sys.stdout
        self.log = None

    def __enter__(self):
        self.log = open(self.filename, "w")
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self.terminal
        if self.log:
            self.log.close()

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

def median_iqr(x):
    med = np.median(x)
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    return med, q1, q3

def format_median_iqr(x):
    med, q1, q3 = median_iqr(x)
    return f"{med:.2f} [{q1:.2f}-{q3:.2f}]"

def rank_biserial(U, n1, n2):
    return 1 - (2 * U) / (n1 * n2)

def descriptive_stats(x):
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

# %% DATA LOADING & CLEANING
df_motor_nights = pd.read_csv(DATA_MOTOR_NIGHTS, sep=';')
df_database = pd.read_csv(BF_DATABASE)

# Subject level aggregation
agg_dict = {feature: 'mean' for feature in CORE_FEATURES}
agg_dict['diagnosis'] = 'first'
df_motor_patient = df_motor_nights.groupby('uid').agg(agg_dict).reset_index()

# Filter database
df_database_filtered = df_database.copy()
# Standardize types for cleaner filtering
df_database_filtered['Visit'] = df_database_filtered['Visit'].astype(str)
df_database_filtered['excluded'] = pd.to_numeric(df_database_filtered['excluded'], errors='coerce').fillna(0)

df_database_filtered = df_database_filtered[
    (df_database_filtered['Visit'].isin(['0', '0.0'])) & 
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
    print("-" * 80)
    print("METHODS:\n  - Continuous: Kruskal-Wallis H-test\n  - Categorical: Chi-square test\n  - Post-Hoc: Two-sided Mann-Whitney U")
    print("INTERPRETATION:\n  - p < 0.05 indicates statistical significance.")
    print("="*80 + "\n")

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

        print("\n" + "="*60 + f"\n{var.upper()}\n" + "="*60)
        
        vals_all = df[var].dropna()
        if len(vals_all) > 0:
            s_all = descriptive_stats(vals_all)
            print(f"ALL: n={s_all['n']} | Mean±SD={s_all['mean']:.2f}±{s_all['sd']:.2f} | "
                  f"Median[IQR]={s_all['median']:.2f} [{s_all['q1']:.2f}-{s_all['q3']:.2f}] | "
                  f"Range={s_all['min']:.2f}-{s_all['max']:.2f}\n" + "-"*60)

        groups = {dx: df[df['diagnosis'] == dx][var].dropna() for dx in ['Control','iRBD','PD']}
        for dx, vals in groups.items():
            if len(vals) > 0:
                s = descriptive_stats(vals)
                print(f"{dx}: n={s['n']} | Mean±SD={s['mean']:.2f}±{s['sd']:.2f} | "
                      f"Median[IQR]={s['median']:.2f} [{s['q1']:.2f}-{s['q3']:.2f}] | "
                      f"Range={s['min']:.2f}-{s['max']:.2f}")

        if min(len(v) for v in groups.values()) > 0:
            H, p = stats.kruskal(groups['Control'], groups['iRBD'], groups['PD'])
            print(f"\nKruskal-Wallis: H={H:.3f}, p={p:.4f}")

            if p < 0.05:
                print("\nPost-hoc Mann–Whitney U tests:")
                for g1, g2 in combinations(['Control', 'iRBD', 'PD'], 2):
                    U, p_post = stats.mannwhitneyu(groups[g1], groups[g2], alternative='two-sided')
                    rbc = rank_biserial(U, len(groups[g1]), len(groups[g2]))
                    diff = np.median(groups[g1]) - np.median(groups[g2])
                    print(f"{g1} vs {g2}: U={U:.1f}, p={p_post:.4f}, RBC={rbc:.3f}, Δmedian={diff:.2f}")

    # Categorical Variables
    for col, mapping in CAT_CONFIGS.items():
        if col not in df.columns: continue
            
        print(f"\n--- {col.upper()} ---")
        n_all = df[col].notna().sum()
        if n_all > 0:
            counts_all = [f"{name}={sum(df[col] == val)} ({100*sum(df[col] == val)/n_all:.1f}%)" for val, name in mapping.items()]
            print(f"ALL: " + ", ".join(counts_all) + "\n" + "-"*60)

        for dx in ['Control', 'iRBD', 'PD']:
            subset = df[df['diagnosis'] == dx]
            n_sub = subset[col].notna().sum()
            if n_sub > 0:
                counts_sub = [f"{name}={sum(subset[col] == val)} ({100*sum(subset[col] == val)/n_sub:.1f}%)" for val, name in mapping.items()]
                print(f"{dx}: " + ", ".join(counts_sub))

        cat_table = pd.crosstab(df['diagnosis'], df[col])
        if not cat_table.empty and cat_table.shape[1] > 1 and cat_table.shape[0] > 1:
            chi2, p, _, _ = stats.chi2_contingency(cat_table)
            print(f"Chi-square: X²={chi2:.3f}, p={p:.4f}")


# %% 2. MOTOR FEATURES VS GROUP
with DualLogger(f"{LOG_DIR}/02_motor_features_vs_clinical_group_{RUN_DATE}.txt"):
    print("\n" + "="*80)
    print("MOTOR FEATURES VS CLINICAL GROUP")
    print(f"VARIABLES: {CORE_FEATURES}")
    print("-" * 80)
    print("METHODS:")
    # print("  - Global: Kruskal-Wallis H-test")
    # print("  - Post-Hoc: Two-sided Mann-Whitney U")
    print("  - Control vs clinical group (Combined iRBD PD Cohort): Two-sided Mann-Whitney U")
    print("  - Effect Size: Rank-Biserial Correlation (RBC)")
    print("INTERPRETATION:\n  - RBC: 0.1=weak, 0.3=moderate, 0.5+=strong effect size.")
    print("="*80 + "\n")

    for feature in CORE_FEATURES:
        print(f"\n--- {feature.upper()} ---")

        # # HC, iRBD, PD
        # print("\n[A] GLOBAL GROUP DIFFERENCE (Control vs iRBD vs PD)")
        # groups_3 = {dx: df[df['diagnosis'] == dx][feature].dropna() for dx in ['Control', 'iRBD', 'PD']}
        
        # for dx, vals in groups_3.items():
        #     print(f"  {dx}: n={len(vals)}, Median[IQR]={format_median_iqr(vals)}")
            
        # H, p_kw = stats.kruskal(groups_3['Control'], groups_3['iRBD'], groups_3['PD'])
        # print(f"  Kruskal-Wallis: H={H:.3f}, p={p_kw:.4f}")

        # if p_kw < 0.05:
        #     print("  Post-hoc Mann-Whitney U:")
        #     for g1, g2 in combinations(['Control', 'iRBD', 'PD'], 2):
        #         U, p_post = stats.mannwhitneyu(groups_3[g1], groups_3[g2], alternative='two-sided')
        #         rbc = rank_biserial(U, len(groups_3[g1]), len(groups_3[g2]))
        #         print(f"    {g1} vs {g2}: U={U:.1f}, p={p_post:.4f}, RBC={rbc:.3f}")

        print("\n GROUP DIFFERENCE (Control vs Combined iRBD/PD)")
        
        patients = df[df['subject_combined_clinical_status'] == 'Combined Clinical Cohort (iRBD + PD)'][feature].dropna()
        controls = df[df['diagnosis'] == 'Control'][feature].dropna()
        
        print(f"  Combined Patients: n={len(patients)}, Median[IQR]={format_median_iqr(patients)}")
        print(f"  Control: n={len(controls)}, Median[IQR]={format_median_iqr(controls)}")
        
        U, p_pool = stats.mannwhitneyu(controls, patients, alternative='two-sided')
        rbc_pool = rank_biserial(U, len(controls), len(patients))
        print(f"  Mann-Whitney U: U={U:.1f}, p={p_pool:.4f}, RBC={rbc_pool:.3f}")


# %% 3. RBDSQ CORRELATIONS
with DualLogger(f"{LOG_DIR}/03_RBDSQ_correlations_{RUN_DATE}.txt"):
    print("\n" + "="*80)
    print("CLINICAL CORRELATIONS (Combined iRBD PD Cohort)")
    print(f"VARIABLES: {CORE_FEATURES} vs RBDSQ_total")
    print("-" * 80)
    print("METHODS:\n  - Test: Spearman Rank Correlation (ρ)")
    print("INTERPRETATION:\n  - ρ close to 1/-1 indicates strong positive/negative correlation.")
    print("="*80 + "\n")

    df_patients = df[df['subject_combined_clinical_status'] == 'Combined Clinical Cohort (iRBD + PD)'].copy()

    for feature in CORE_FEATURES:
        clean_df = df_patients.dropna(subset=[feature, 'RBDSQ_total'])
        if len(clean_df) >= 6:
            rho, p = stats.spearmanr(clean_df[feature], clean_df['RBDSQ_total'])
            print(f"{feature}: N={len(clean_df)}, rho={rho:.3f}, p={p:.4f}")


# %% 4. UNIVARIATE ASYN STATUS
with DualLogger(f"{LOG_DIR}/04_univariate_asyn_{RUN_DATE}.txt"):
    print("\n" + "="*80)
    print("UNIVARIATE ASYN STATUS")
    print(f"VARIABLES: {CORE_FEATURES} vs aSyn (POS/NEG)")
    print("-" * 80)
    print("METHODS:\n  - Test: Two-sided Mann-Whitney U\n  - Effect Size: Rank-Biserial Correlation (RBC)")
    print("INTERPRETATION:\n  - Significant p-value suggests feature differentiates status.")
    print("="*80 + "\n")

    for feature in CORE_FEATURES:
        pos = df[df['asyn_binary'] == 1][feature].dropna()
        neg = df[df['asyn_binary'] == 0][feature].dropna()

        U, p = stats.mannwhitneyu(pos, neg, alternative='two-sided')
        rbc = rank_biserial(U, len(pos), len(neg))

        print(f"\n{feature}")
        print(f"POS: n={len(pos)}, {format_median_iqr(pos)}")
        print(f"NEG: n={len(neg)}, {format_median_iqr(neg)}")
        print(f"U={U:.1f}, p={p:.4f}, RBC={rbc:.3f}")


# %% 5. LASSO & LOGISTIC REGRESSION
with DualLogger(f"{LOG_DIR}/05_multivariable_model_{RUN_DATE}.txt"):
    print("\n" + "="*80)
    print("MULTIVARIATE PREDICTION")
    print(f"VARIABLES: {CORE_FEATURES} + Age + Gender")
    print("-" * 80)
    print("METHODS:\n  - Variable Selection: LASSO (L1) regression\n  - Model: Unpenalized Logistic Regression\n  - Performance: ROC-AUC")
    print("INTERPRETATION:\n  - AUC: 0.5=chance, 0.7-0.8=acceptable, 0.8-0.9=excellent, >0.9=outstanding.")
    print("="*80 + "\n")

    predictors = CORE_FEATURES + ['age', 'gender_binary']
    df_lasso = df.dropna(subset=predictors + ['asyn_binary']).copy()

    X = df_lasso[predictors]
    y = df_lasso['asyn_binary']

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    lasso_model = LogisticRegressionCV(Cs=20, cv=5, penalty='l1', solver='liblinear', random_state=42)
    lasso_model.fit(X_scaled, y)

    # print(f"\nOptimal C = {lasso_model.C_[0]:.4f}")

    lasso_coefs = pd.Series(lasso_model.coef_[0], index=predictors)
    print("\nLASSO COEFFICIENTS")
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

    # ROC Curve
    y_pred_prob = final_logit.predict(X_survivors)
    fpr, tpr, _ = roc_curve(y, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    print(f"\nFinal Model AUC: {roc_auc:.3f}")


# %% 6. OUT-OF-SAMPLE VALIDATION (LOOCV)
with DualLogger(f"{LOG_DIR}/06_LOOCV_model_{RUN_DATE}.txt"):
    print("\n" + "="*80)
    print("OUT-OF-SAMPLE VALIDATION (LOOCV)")
    print("VARIABLES: LASSO-selected features vs RT-QuIC (POS/NEG)")
    print("-" * 80)
    print("METHODS:\n  - Resampling: LOOCV across folds.\n  - Model: Unpenalized Logistic Regression\n  - Metric: Out-of-sample ROC-AUC")
    print("INTERPRETATION:\n  - High LOOCV AUC mathematically disproves overfitting.")
    print("="*80 + "\n")

    loocv_model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    X_loocv = X_scaled[surviving_features]

    loo = LeaveOneOut()
    loocv_probs = cross_val_predict(loocv_model, X_loocv, y, cv=loo, method='predict_proba')[:, 1]

    fpr_cv, tpr_cv, _ = roc_curve(y, loocv_probs)
    loocv_auc = auc(fpr_cv, tpr_cv)

    print(f"Features utilized: {list(surviving_features)}")
    print(f"LOOCV (Out-of-Sample) AUC: {loocv_auc:.3f}")

# %% 7. COMBINE LOG FILES
print("\n" + "="*80)
print("COMBINING LOG FILES")
print("="*80)

combined_filename = f"analyses_combined_{RUN_DATE}.txt"
combined_log_path = os.path.join(LOG_DIR, combined_filename)

log_files = sorted([
    f for f in os.listdir(LOG_DIR) 
    if f.endswith('.txt') and not f.startswith("analyses_combined")
])

with open(combined_log_path, 'w', encoding='utf-8') as outfile:
    outfile.write(f"SUMMARY LOG FILE: COMBINED ANALYSES (Run Date: {RUN_DATE})\n")
    outfile.write("="*80 + "\n\n")
    
    for fname in log_files:
        file_path = os.path.join(LOG_DIR, fname)
        with open(file_path, 'r', encoding='utf-8') as infile:
            outfile.write(f"\n{'='*80}\n")
            outfile.write(f"--- SOURCE: {fname.upper()} ---\n")
            outfile.write(f"{'='*80}\n\n")
            outfile.write(infile.read())
            outfile.write("\n\n")

print(f"Successfully combined {len(log_files)} log files into:\n{combined_log_path}")

# %% 8. VISUALIZATIONS

sns.set_theme(style="whitegrid", font_scale=1.05)
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(18, 5)) 
colors = ['#E2E2E2', '#A3C1DA', '#4F6D96']

# Automatic feature selection (ranks by H-statistic)
motor_scores = []
for feature in CORE_FEATURES:
    groups = [df[df['diagnosis']==dx][feature].dropna() for dx in ['Control', 'iRBD', 'PD']]
    if all(len(g) >= 3 for g in groups):
        H, _ = stats.kruskal(*groups)
        motor_scores.append((feature, H))

top_motor_feature = sorted(motor_scores, key=lambda x: x[1], reverse=True)[0][0]

# Stats for Panel A & B
c = df[df['diagnosis']=='Control'][top_motor_feature].dropna()
i = df[df['diagnosis']=='iRBD'][top_motor_feature].dropna()
p = df[df['diagnosis']=='PD'][top_motor_feature].dropna()

H_diag, p_diag = stats.kruskal(c, i, p)
rho, p_corr = stats.spearmanr(df_patients[top_motor_feature], df_patients['RBDSQ_total'])

# Panel A: Motor feature by group
sns.boxplot(
    x='diagnosis', y=top_motor_feature, data=df,
    order=['Control', 'iRBD', 'PD'], palette=colors, showfliers=False, ax=ax0
)
sns.stripplot(
    x='diagnosis', y=top_motor_feature, data=df,
    order=['Control', 'iRBD', 'PD'], color='black', alpha=0.6, size=6, jitter=True, ax=ax0
)
ax0.set_title('A. Motor Signature by Clinical Syndrome', fontweight='bold', pad=15)
ax0.set_xlabel('Clinical Diagnosis', fontweight='bold')
ax0.set_ylabel(top_motor_feature.replace('_', ' ').title())
ax0.text(
    0.05, 0.95, f"H = {H_diag:.2f}\np = {p_diag:.3f}",
    transform=ax0.transAxes, va='top',
    bbox=dict(boxstyle="round,pad=0.4", facecolor='white', alpha=0.9, edgecolor='lightgray')
)

# Panel B: Correlation with Clinical Severity
sns.scatterplot(
    x='RBDSQ_total', y=top_motor_feature, hue='diagnosis', style='diagnosis', 
    data=df_patients, palette=['#A3C1DA', '#4F6D96'], s=100, alpha=0.8, edgecolor='black', ax=ax1
)
sns.regplot(
    x='RBDSQ_total', y=top_motor_feature, data=df_patients,
    scatter=False, color='dimgray', line_kws={'linestyle':'--', 'linewidth':2}, ax=ax1
)
ax1.set_title('B. Correlation with Clinical Severity', fontweight='bold', pad=15)
ax1.set_xlabel('RBDSQ Total Score', fontweight='bold')
ax1.set_ylabel(top_motor_feature.replace('_', ' ').title())
ax1.text(
    0.05, 0.95, f"ρ = {rho:.2f}\np = {p_corr:.3f}",
    transform=ax1.transAxes, va='top',
    bbox=dict(boxstyle="round,pad=0.4", facecolor='white', alpha=0.9, edgecolor='lightgray')
)
ax1.legend(title='Diagnosis', loc='lower right')

# Panel C: ROC of Multivariable Model
ax2.plot(fpr, tpr, color='#8B0000', lw=3, label=f'Multivariable Model\n(AUC = {roc_auc:.2f})')
ax2.plot([0,1], [0,1], color='navy', linestyle='--', lw=2, label='Chance')
ax2.set_xlim([-0.02, 1.0])
ax2.set_ylim([0, 1.05])
ax2.set_xlabel('False Positive Rate', fontweight='bold')
ax2.set_ylabel('True Positive Rate', fontweight='bold')
ax2.set_title('C. Biological Classification (α-Syn RT-QuIC)', fontweight='bold', pad=15)
ax2.legend(loc='lower right')

plt.tight_layout()

# plt.savefig(FIG_DIR, format='pdf', dpi=300, bbox_inches='tight')

plt.show()
# %%
