# %% IMPORTS & SETUP
import sys
import os
import pandas as pd
import numpy as np
import scipy.stats as stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
from itertools import combinations

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

os.makedirs('results/logs', exist_ok=True)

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

# --- DATA LOADING & CLEANING ---
# Replace with your actual paths
df_motor_nights = pd.read_csv("data/COHORT_motor_features_MDS_19062026.csv", sep=';')
df_clinical = pd.read_csv("data/alicia__20260506_113852.csv")

core_features = ['power_skew', 'loc_first_min_mag_mean', 'peaks_per_sec_iqr', 'med_dur_sec', 'sp_entropy_std']
agg_dict = {feature: 'mean' for feature in core_features}
agg_dict['diagnosis'] = 'first'

# Patient level aggregation
df_motor_patient = df_motor_nights.groupby('uid').agg(agg_dict).reset_index()

# Filter clinical data to baseline only
df_clinical_filtered = df_clinical[df_clinical['Visit'].isin([0, '0', '0.0'])].copy()
df_clinical_filtered = df_clinical_filtered[~df_clinical_filtered['excluded'].isin([1, 1.0, '1', '1.0'])]
df_clinical_filtered = df_clinical_filtered[
    (df_clinical_filtered['CSF_SynucleinAlpha_RTQuIC'].notna()) & 
    (df_clinical_filtered['CSF_SynucleinAlpha_RTQuIC'] != 'Inconclusive')
]
df_clinical_filtered['rtqic_binary'] = df_clinical_filtered['CSF_SynucleinAlpha_RTQuIC'].map({'POS': 1, 'NEG': 0})

# Merge and clean
df = pd.merge(df_motor_patient, df_clinical_filtered, on='uid', how='inner')
df = df.dropna(subset=['power_skew'])

# Prep Covariates
nights_df = df_motor_nights.groupby('uid').size().reset_index(name='total_nights')
if 'total_nights' in df.columns: df = df.drop(columns=['total_nights'])
df = pd.merge(df, nights_df, on='uid', how='left')

# Calculate RBDSQ
rbdsq_cols = [col for col in df.columns if 'RBDSQ_' in col and 'total' not in col]
df['RBDSQ_total'] = df[rbdsq_cols].sum(axis=1)

# Format gender directly (0=Man, 1=Woman) without cat.codes
df['gender_binary'] = pd.to_numeric(df['gender_baseline_variable'], errors='coerce')

# Create the Pooled Patient Variable
df['patient_status'] = df['diagnosis'].apply(lambda x: 'Control' if x == 'Control' else 'Combined Patient Cohort')


# %% 1. DEMOGRAPHICS

# Continuous variables
continuous_vars = ['age', 'education_level_years_baseline_variable', 'total_nights', 'RBDSQ_total', 'hoen_and_yahr']

sys.stdout = Logger("results/logs/01_demographics.txt")
print("\n" + "="*80)
print("DEMOGRAPHICS & CLINICAL DESCRIPTIONS")
print(f"VARIABLES: {continuous_vars} + Gender, Handedness, Wrist")
print("-" * 80)
print("METHODS:")
print("  - Continuous: Kruskal-Wallis H-test")
print("  - Categorical: Chi-square test of independence")
print("  - Post-Hoc: Two-sided Mann-Whitney U")
print("INTERPRETATION:")
print("  - p < 0.05 indicates statistical significance.")
print("="*80 + "\n")

print(
    f"Total N={len(df)} | "
    f"Control={sum(df['diagnosis']=='Control')} | "
    f"iRBD={sum(df['diagnosis']=='iRBD')} | "
    f"PD={sum(df['diagnosis']=='PD')}"
)

print(
    f"RT-QuIC POS={df['rtqic_binary'].sum()} | "
    f"NEG={len(df)-df['rtqic_binary'].sum()}"
)

# Descriptive statistics helper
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

for var in continuous_vars:
    if var not in df.columns:
        continue

    print("\n" + "="*60)
    print(var.upper())
    print("="*60)

    # OVERALL COHORT STATS
    vals_all = df[var].dropna()
    if len(vals_all) > 0:
        s_all = descriptive_stats(vals_all)
        print(
            f"ALL: "
            f"n={s_all['n']} | "
            f"Mean±SD={s_all['mean']:.2f}±{s_all['sd']:.2f} | "
            f"Median[IQR]={s_all['median']:.2f} [{s_all['q1']:.2f}-{s_all['q3']:.2f}] | "
            f"Range={s_all['min']:.2f}-{s_all['max']:.2f}\n"
            f"------------------------------------------------------------"
        )

    groups = {}

    for dx in ['Control','iRBD','PD']:
        vals = df[df['diagnosis'] == dx][var].dropna()
        groups[dx] = vals
        if len(vals) > 0:
            s = descriptive_stats(vals)
            print(
                f"{dx}: "
                f"n={s['n']} | "
                f"Mean±SD={s['mean']:.2f}±{s['sd']:.2f} | "
                f"Median[IQR]={s['median']:.2f} [{s['q1']:.2f}-{s['q3']:.2f}] | "
                f"Range={s['min']:.2f}-{s['max']:.2f}"
            )

    # KRUSKAL–WALLIS
    if min(len(v) for v in groups.values()) > 0:
        H, p = stats.kruskal(groups['Control'], groups['iRBD'], groups['PD'])
        print(f"\nKruskal-Wallis: H={H:.3f}, p={p:.4f}")

        # POST-HOC
        if p < 0.05:
            print("\nPost-hoc Mann–Whitney U tests:")
            for g1, g2 in combinations(['Control', 'iRBD', 'PD'], 2):
                U, p_post = stats.mannwhitneyu(groups[g1], groups[g2], alternative='two-sided')
                rbc = rank_biserial(U, len(groups[g1]), len(groups[g2]))
                median_diff = np.median(groups[g1]) - np.median(groups[g2])
                
                print(
                    f"{g1} vs {g2}: "
                    f"U={U:.1f}, "
                    f"p={p_post:.4f}, "
                    f"RBC={rbc:.3f}, "
                    f"Δmedian={median_diff:.2f}"
                )

cat_configs = {
    'gender_binary': {0: 'Men', 1: 'Women'},
    'handedness_baseline_variable': {1: 'Right-Handed', 2: 'Left-Handed', 3: 'Ambidextrous'},
    'wrist_worn': {1: 'Right-Wrist', 2: 'Left-Wrist'}
}

for col, mapping in cat_configs.items():
    if col not in df.columns:
        continue
        
    print(f"\n--- {col.upper()} ---")

    # ALL Cohort
    n_all = df[col].notna().sum()
    if n_all > 0:
        counts_all = [f"{name}={sum(df[col] == val)} ({100*sum(df[col] == val)/n_all:.1f}%)" for val, name in mapping.items()]
        print(f"ALL: " + ", ".join(counts_all))
        print("------------------------------------------------------------")

    # By Group
    for dx in ['Control', 'iRBD', 'PD']:
        subset = df[df['diagnosis'] == dx]
        n_sub = subset[col].notna().sum()
        if n_sub > 0:
            counts_sub = [f"{name}={sum(subset[col] == val)} ({100*sum(subset[col] == val)/n_sub:.1f}%)" for val, name in mapping.items()]
            print(f"{dx}: " + ", ".join(counts_sub))

    # Chi-Square
    cat_table = pd.crosstab(df['diagnosis'], df[col])
    # Only run chi-square if there is enough comparative data
    if not cat_table.empty and cat_table.shape[1] > 1 and cat_table.shape[0] > 1:
        chi2, p, dof, _ = stats.chi2_contingency(cat_table)
        print(f"Chi-square: X²={chi2:.3f}, p={p:.4f}")

sys.stdout = sys.__stdout__

# %% 2. ACCELEROMETRY VS DIAGNOSIS

sys.stdout = Logger("results/logs/02_accelerometry_vs_diagnosis.txt")
print("\n" + "="*80)
print("ACCELEROMETRY FEATURES VS CLINICAL DIAGNOSIS")
print(f"VARIABLES: {core_features}")
print("-" * 80)
print("METHODS:")
print("  - Global: Kruskal-Wallis H-test")
print("  - Post-Hoc: Two-sided Mann-Whitney U")
print("  - Binary Comparison: Two-sided Mann-Whitney U")
print("  - Effect Size: Rank-Biserial Correlation (RBC)")
print("INTERPRETATION:")
print("  - RBC: 0.1=weak, 0.3=moderate, 0.5+=strong effect size.")
print("="*80 + "\n")

for feature in core_features:
    print(f"\n--- {feature.upper()} ---")
    
    # 1. THREE-GROUP COMPARISON (Control, iRBD, PD)
    print("\n[A] GLOBAL GROUP DIFFERENCE (Control vs iRBD vs PD)")
    groups_3 = {dx: df[df['diagnosis'] == dx][feature].dropna() for dx in ['Control', 'iRBD', 'PD']}
    
    for dx, vals in groups_3.items():
        print(f"  {dx}: n={len(vals)}, Median[IQR]={format_median_iqr(vals)}")
        
    H, p_kw = stats.kruskal(groups_3['Control'], groups_3['iRBD'], groups_3['PD'])
    print(f"  Kruskal-Wallis: H={H:.3f}, p={p_kw:.4f}")

    if p_kw < 0.05:
        print("  Post-hoc Mann-Whitney U:")
        for g1, g2 in combinations(['Control', 'iRBD', 'PD'], 2):
            U, p_post = stats.mannwhitneyu(groups_3[g1], groups_3[g2], alternative='two-sided')
            rbc = rank_biserial(U, len(groups_3[g1]), len(groups_3[g2]))
            print(f"    {g1} vs {g2}: U={U:.1f}, p={p_post:.4f}, RBC={rbc:.3f}")

    # 2. BINARY COMPARISON (Control vs Combined Patients)
    print("\n[B] BINARY GROUP DIFFERENCE (Control vs Combined iRBD/PD)")
    patients = df[df['patient_status'] == 'Combined Patient Cohort'][feature].dropna()
    controls = df[df['diagnosis'] == 'Control'][feature].dropna()
    
    print(f"  Combined Patients: n={len(patients)}, Median[IQR]={format_median_iqr(patients)}")
    print(f"  Control: n={len(controls)}, Median[IQR]={format_median_iqr(controls)}")
    
    U, p_pool = stats.mannwhitneyu(controls, patients, alternative='two-sided')
    rbc_pool = rank_biserial(U, len(controls), len(patients))
    print(f"  Mann-Whitney U: U={U:.1f}, p={p_pool:.4f}, RBC={rbc_pool:.3f}")

sys.stdout = sys.__stdout__

# %% 3. CLINICAL CORRELATIONS

sys.stdout = Logger("results/logs/03_clinical_correlations.txt")
print("\n" + "="*80)
print("CLINICAL CORRELATIONS (Combined Patient Cohort)")
print(f"VARIABLES: {core_features} vs RBDSQ_total")
print("-" * 80)
print("METHODS:")
print("  - Test: Spearman Rank Correlation (ρ)")
print("INTERPRETATION:")
print("  - ρ close to 1/-1 indicates strong positive/negative correlation.")
print("="*80 + "\n")

df_patients = df[df['patient_status'] == 'Combined Patient Cohort'].copy()

for feature in core_features:
    clean_df = df_patients.dropna(subset=[feature, 'RBDSQ_total'])
    if len(clean_df) < 6:
        continue
    rho, p = stats.spearmanr(clean_df[feature], clean_df['RBDSQ_total'])
    print(f"{feature}: N={len(clean_df)}, rho={rho:.3f}, p={p:.4f}")

sys.stdout = sys.__stdout__

# %% 4. UNIVARIATE BIOLOGY

sys.stdout = Logger("results/logs/04_univariate_biology.txt")
print("\n" + "="*80)
print("UNIVARIATE BIOLOGY (RT-QuIC)")
print(f"VARIABLES: {core_features} vs RT-QuIC (POS/NEG)")
print("-" * 80)
print("METHODS:")
print("  - Test: Two-sided Mann-Whitney U")
print("  - Effect Size: Rank-Biserial Correlation (RBC)")
print("INTERPRETATION:")
print("  - Significant p-value suggests feature differentiates biological status.")
print("="*80 + "\n")

for feature in core_features:
    pos = df[df['rtqic_binary'] == 1][feature].dropna()
    neg = df[df['rtqic_binary'] == 0][feature].dropna()

    U, p = stats.mannwhitneyu(pos, neg, alternative='two-sided')
    rbc = rank_biserial(U, len(pos), len(neg))

    print(f"\n{feature}")
    print(f"POS: n={len(pos)}, {format_median_iqr(pos)}")
    print(f"NEG: n={len(neg)}, {format_median_iqr(neg)}")
    print(f"U={U:.1f}, p={p:.4f}, RBC={rbc:.3f}")

sys.stdout = sys.__stdout__

# %% 5 & 6. LASSO & LOGISTIC REGRESSION

sys.stdout = Logger("results/logs/05_multivariable_model.txt")
print("\n" + "="*80)
print("MULTIVARIATE PREDICTION")
print(f"VARIABLES: {core_features} + Age + Gender")
print("-" * 80)
print("METHODS:")
print("  - Selection: LASSO (L1) regression")
print("  - Model: Unpenalized Logistic Regression")
print("  - Performance: ROC-AUC")
print("INTERPRETATION:")
print("  - AUC: 0.5=chance, 0.7-0.8=acceptable, 0.8-0.9=excellent, >0.9=outstanding.")
print("="*80 + "\n")

predictors = core_features + ['age', 'gender_binary']
df_lasso = df.dropna(subset=predictors + ['rtqic_binary']).copy()

X = df_lasso[predictors]
y = df_lasso['rtqic_binary']

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

lasso_model = LogisticRegressionCV(Cs=20, cv=5, penalty='l1', solver='liblinear', random_state=42)
lasso_model.fit(X_scaled, y)

# print(f"\nOptimal C = {lasso_model.C_[0]:.4f}")

lasso_coefs = pd.Series(lasso_model.coef_[0], index=predictors)
print("\nLASSO COEFFICIENTS")
print(lasso_coefs.sort_values(key=np.abs, ascending=False))

surviving_features = [feature for feature, coef in zip(predictors, lasso_model.coef_[0]) if coef != 0]
print(f"\nFeatures selected by LASSO: {surviving_features}")

X_survivors = sm.add_constant(X_scaled[surviving_features])
final_logit = sm.Logit(y.reset_index(drop=True), X_survivors).fit(disp=0)

params = final_logit.params
conf = final_logit.conf_int()
conf.columns = ['2.5%', '97.5%']
odds_ratios = np.exp(params)
conf_or = np.exp(conf)
p_vals = final_logit.pvalues

print("\nFinal Model Odds Ratios (Per 1 SD change):")
for feature in surviving_features:
    print(f"  {feature}: OR = {odds_ratios[feature]:5.2f} (95% CI: {conf_or.loc[feature, '2.5%']:4.2f}-{conf_or.loc[feature, '97.5%']:4.2f}), p = {p_vals[feature]:.4f}")

# ROC Curve Calculation
y_pred_prob = final_logit.predict(X_survivors)
fpr, tpr, _ = roc_curve(y, y_pred_prob)
roc_auc = auc(fpr, tpr)

print(f"\nFinal Model AUC: {roc_auc:.3f}")

sys.stdout = sys.__stdout__

# %% FIGURE

sns.set_theme(style="whitegrid", font_scale=1.05)
fig, axes = plt.subplots(1, 3, figsize=(18, 5)) 

ax0, ax1, ax2 = axes
colors = ['#E2E2E2', '#A3C1DA', '#4F6D96']

# Automatic feature selection (ranks by H-statistic)
motor_scores = []
for feature in core_features:
    c = df[df['diagnosis']=='Control'][feature].dropna()
    i = df[df['diagnosis']=='iRBD'][feature].dropna()
    p = df[df['diagnosis']=='PD'][feature].dropna()

    if min(len(c), len(i), len(p)) < 3:
        continue

    H, _ = stats.kruskal(c, i, p)
    motor_scores.append((feature, H))

top_motor_feature = sorted(motor_scores, key=lambda x: x[1], reverse=True)[0][0]
df_patients = df[df['patient_status']=='Combined Patient Cohort']

# Stats for panel A
c = df[df['diagnosis']=='Control'][top_motor_feature].dropna()
i = df[df['diagnosis']=='iRBD'][top_motor_feature].dropna()
p = df[df['diagnosis']=='PD'][top_motor_feature].dropna()

H_diag, p_diag = stats.kruskal(c, i, p)
rho, p_corr = stats.spearmanr(df_patients[top_motor_feature], df_patients['RBDSQ_total'])


# PANEL A — DIAGNOSIS (Swarm + Boxplot)

sns.boxplot(
    x='diagnosis', y=top_motor_feature, data=df,
    order=['Control', 'iRBD', 'PD'],
    palette=colors, showfliers=False, ax=ax0
)
sns.stripplot(
    x='diagnosis', y=top_motor_feature, data=df,
    order=['Control', 'iRBD', 'PD'],
    color='black', alpha=0.6, size=6, jitter=True, ax=ax0
)

ax0.set_title('A. Motor Signature by Clinical Syndrome', fontweight='bold', pad=15)
ax0.set_xlabel('Clinical Diagnosis', fontweight='bold')
ax0.set_ylabel(top_motor_feature.replace('_', ' ').title())

ax0.text(
    0.05, 0.95, f"H = {H_diag:.2f}\np = {p_diag:.3f}",
    transform=ax0.transAxes, va='top',
    bbox=dict(boxstyle="round,pad=0.4", facecolor='white', alpha=0.9, edgecolor='lightgray')
)


# PANEL B — CLINICAL CORRELATION (scatter + reg plot)

sns.scatterplot(
    x='RBDSQ_total', y=top_motor_feature, hue='diagnosis',
    style='diagnosis', data=df_patients, palette=['#A3C1DA', '#4F6D96'], 
    s=100, alpha=0.8, edgecolor='black', ax=ax1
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


# PANEL C — ROC of multivariable model

ax2.plot(fpr, tpr, color='#8B0000', lw=3, label=f'Multivariable Model\n(AUC = {roc_auc:.2f})')
ax2.plot([0,1], [0,1], color='navy', linestyle='--', lw=2, label='Chance')

ax2.set_xlim([-0.02, 1.0])
ax2.set_ylim([0, 1.05])
ax2.set_xlabel('False Positive Rate', fontweight='bold')
ax2.set_ylabel('True Positive Rate', fontweight='bold')
ax2.set_title(r'C. Biological Classification ($\alpha$-Syn RT-QuIC)', fontweight='bold', pad=15)
ax2.legend(loc='lower right')

plt.tight_layout()
plt.show()
# %%