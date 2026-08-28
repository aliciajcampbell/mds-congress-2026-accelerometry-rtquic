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
import statsmodels.formula.api as smf  # Added for Mixed-Effects Models
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler

warnings.simplefilter(action='ignore', category=FutureWarning)

# %% CONFIG
# --- INDEPENDENT OUTPUT SWITCHES ---
SAVE_LOGS = True   
SAVE_FIGURES = True   
SAVE_TABLES = True   
# -----------------------------------

DATA_MOTOR_NIGHTS = "data/COHORT_motor_features_19062026.csv"
BF_DATABASE = "data/alicia__20260506_113852.csv"
LOG_DIR = "results_adpd"
FIG_DIR = "results_adpd/figures"
RUN_DATE = datetime.now().strftime("%Y-%m-%d")

# Base features from nightly data
CORE_FEATURES = [
    'power_skew', 
    'loc_first_min_mag_mean', 
    'peaks_per_sec_iqr', 
    'med_dur_sec', 
    'sp_entropy_std'
]

# New target features for variability analysis (Coefficient of Variation)
CV_FEATURES = [f"{feat}_cv" for feat in CORE_FEATURES]

CONTINUOUS_VARS = ['age', 'total_nights', 'hoen_and_yahr']

CAT_CONFIGS = {
    'gender_binary': {0: 'Men', 1: 'Women'},
    'handedness_baseline_variable': {1: 'Right-Handed', 2: 'Left-Handed', 3: 'Ambidextrous'},
    'wrist_worn': {1: 'Right-Wrist', 2: 'Left-Wrist'}
}

if SAVE_LOGS or SAVE_TABLES: os.makedirs(LOG_DIR, exist_ok=True)
if SAVE_FIGURES: os.makedirs(FIG_DIR, exist_ok=True)

# %% FUNCTIONS
class DualLogger:
    def __init__(self, filename):
        self.filename = filename
        self.terminal = sys.stdout
        self.log = None
    def __enter__(self):
        if SAVE_LOGS: self.log = open(self.filename, "w", encoding='utf-8')
        sys.stdout = self
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self.terminal
        if self.log: self.log.close()
    def write(self, message):
        self.terminal.write(message)
        if self.log: self.log.write(message)
    def flush(self):
        self.terminal.flush()
        if self.log: self.log.flush()

def descriptive_stats(x):
    x = pd.Series(x).dropna()
    return {'n': len(x), 'mean': np.mean(x), 'sd': np.std(x, ddof=1), 
            'median': np.median(x), 'q1': np.percentile(x, 25), 
            'q3': np.percentile(x, 75), 'min': np.min(x), 'max': np.max(x)}

def format_median_iqr(x):
    s = descriptive_stats(x)
    return f"{s['median']:.3f} [{s['q1']:.3f}-{s['q3']:.3f}]"

def rank_biserial(U, n1, n2):
    return 1 - (2 * U) / (n1 * n2)

def format_p_val(p):
    return "< .001" if p < 0.001 else f"= {p:.3f}"

def get_cohort_descriptives(g):
    """Helper function to cleanly format cohort demographics and descriptives"""
    n = len(g)
    
    # Age
    age_m, age_sd = g['age'].mean(), g['age'].std()
    age_str = f"{age_m:.1f} ± {age_sd:.1f}" if pd.notna(age_m) else "N/A"
    
    # Gender (0 = Men, based on CAT_CONFIGS)
    men_count = (g['gender_binary'] == 0).sum()
    men_pct = (men_count / n * 100) if n > 0 else 0
    
    # Total Nights
    nights_m, nights_sd = g['total_nights'].mean(), g['total_nights'].std()
    nights_str = f"{nights_m:.1f} ± {nights_sd:.1f}" if pd.notna(nights_m) else "N/A"
        
    return pd.Series({
        'N': n,
        'Age (Mean ± SD)': age_str,
        'Men (N, %)': f"{men_count} ({men_pct:.1f}%)",
        'Total Nights (Mean ± SD)': nights_str
    })

# %% DATA LOADING, CV CALCULATION, CLEANING & AGGREGATION
df_motor_nights = pd.read_csv(DATA_MOTOR_NIGHTS, sep=';')
df_database = pd.read_csv(BF_DATABASE)

# 1. Calculate Subject-Level Mean, SD, and CV
grouped_nights = df_motor_nights.groupby('uid')
df_mean = grouped_nights[CORE_FEATURES].mean().add_suffix('_mean')
df_std = grouped_nights[CORE_FEATURES].std(ddof=1).add_suffix('_std')

# Calculate Night-to-Night CV per patient using dictionary comprehension
cv_data = {
    f'{f}_cv': df_std[f'{f}_std'] / df_mean[f'{f}_mean'].replace(0, np.nan).abs() 
    for f in CORE_FEATURES
}
df_cv = pd.DataFrame(cv_data)

# Concatenate everything at once to prevent fragmentation
df_motor_patient = pd.concat([df_mean, df_std, df_cv], axis=1).reset_index()
df_motor_patient['diagnosis'] = grouped_nights['diagnosis'].first().values

# 2. Filter Database
df_database_filtered = df_database.copy()
df_database_filtered['Visit'] = df_database_filtered['Visit'].astype(str)
df_database_filtered['excluded'] = pd.to_numeric(df_database_filtered['excluded'], errors='coerce').fillna(0)

df_database_filtered = df_database_filtered[
    (df_database_filtered['Visit'].isin(['0', '0.0'])) & 
    (df_database_filtered['excluded'] != 1) &
    (df_database_filtered['CSF_SynucleinAlpha_RTQuIC'].notna()) & 
    (df_database_filtered['CSF_SynucleinAlpha_RTQuIC'] != 'Inconclusive')
]

df_database_filtered['asyn_binary'] = df_database_filtered['CSF_SynucleinAlpha_RTQuIC'].map({'POS': 1, 'NEG': 0})

# 3. Merge Datasets for Subject-Level Analysis
df = pd.merge(df_motor_patient, df_database_filtered, on='uid', how='inner')
df = df.dropna(subset=['power_skew_cv']) # Drop if unable to calculate variability

# Prepare Demographics
nights_df = df_motor_nights.groupby('uid').size().reset_index(name='total_nights')
if 'total_nights' in df.columns: df = df.drop(columns=['total_nights'])
df = pd.merge(df, nights_df, on='uid', how='left')

df['gender_binary'] = pd.to_numeric(df['gender_baseline_variable'], errors='coerce')
df['subject_combined_clinical_status'] = np.where(df['diagnosis'] == 'Control', 'Control', 'Combined Clinical Cohort (iRBD + PD)')

# 4. Create Long Format Dataset for Mixed-Effects Models
keep_cols = ['uid', 'gender_baseline_variable', 'asyn_binary', 'age']
df_db_subset = df_database_filtered[keep_cols]

df_long = pd.merge(df_motor_nights, df_db_subset, on='uid', how='inner').copy()
df_long['gender_binary'] = pd.to_numeric(df_long['gender_baseline_variable'], errors='coerce')

# %% 1. COHORT DESCRIPTIVES & CLINICAL DISTRIBUTION
with DualLogger(f"{LOG_DIR}/01_Cohort_Descriptives_{RUN_DATE}.txt"):
    print("\n" + "="*80)
    print("COHORT DESCRIPTIVES & CLINICAL DIAGNOSIS BY α-SYNUCLEIN STATUS")
    print("="*80)

    # 1. Basic Cross-Tabulation
    print("\n--- 1. Clinical Diagnosis Breakdown ---")
    clinical_breakdown = pd.crosstab(
        df['diagnosis'], 
        df['asyn_binary'], 
        margins=True, 
        margins_name="Total"
    )
    clinical_breakdown.columns = ['α-Syn Negative', 'α-Syn Positive', 'Total']
    print(clinical_breakdown)

    # 2. Descriptives for main α-Syn Groups
    print("\n--- 2. Cohort Descriptives: α-Syn Main Groups ---")
    desc_asyn = df.groupby('asyn_binary').apply(get_cohort_descriptives)
    desc_asyn.index = ['α-Syn Negative (0)', 'α-Syn Positive (1)']
    print(desc_asyn.to_string())

    # 3. Descriptives for Diagnosis x α-Syn Subgroups
    print("\n--- 3. Cohort Descriptives: Diagnosis by α-Syn Status ---")
    desc_subgroups = df.groupby(['diagnosis', 'asyn_binary']).apply(get_cohort_descriptives)

    # Rename the secondary index for readability
    desc_subgroups.index = desc_subgroups.index.set_levels(['α-Syn-', 'α-Syn+'], level=1)
    desc_subgroups.index.names = ['Clinical Diagnosis', 'Biomarker Status']

    print(desc_subgroups.to_string())

# %% 2. UNIVARIATE ASYN STATUS (VARIABILITY)
with DualLogger(f"{LOG_DIR}/02_Univariate_Asyn_Variability_{RUN_DATE}.txt"):
    print("\n" + "="*80 + "\nUNIVARIATE ASYN STATUS (VARIABILITY)\n" + "="*80)

    for cv_feat in CV_FEATURES:
        pos = df[df['asyn_binary'] == 1][cv_feat].dropna()
        neg = df[df['asyn_binary'] == 0][cv_feat].dropna()

        print(f"\n--- {cv_feat.upper()} ---")
        if len(pos) > 0 and len(neg) > 0:
            U, p = stats.mannwhitneyu(pos, neg, alternative='two-sided')
            rbc = rank_biserial(U, len(pos), len(neg))
            print(f"POS: n={len(pos)}, {format_median_iqr(pos)}")
            print(f"NEG: n={len(neg)}, {format_median_iqr(neg)}")
            print(f"U={U:.1f}, p={p:.4f}, RBC={rbc:.3f}")

# %% 3. LINEAR MIXED-EFFECTS MODELS (NIGHTLY DATA)
with DualLogger(f"{LOG_DIR}/03_Linear_Mixed_Models_{RUN_DATE}.txt"):
    print("\n" + "="*80 + "\nLINEAR MIXED-EFFECTS MODELS (NIGHTLY DATA)\n" + "="*80)
    print("Continuous variables have been Z-scored (standardized) for model convergence.")
    print("Note: 'power_skew' was first log-transformed to correct for severe positive skew prior to Z-scoring.\n")

    for feat in CORE_FEATURES:
        print(f"\n{'='*40}\nLMM for Target Feature: {feat} (Z-Scored)\n{'='*40}")
        
        # Drop NaNs for the specific model
        model_data = df_long[['uid', feat, 'asyn_binary', 'age', 'gender_binary']].dropna().copy()
        
        # 1. SHAPE CORRECTION: Normalize the heavy tail for the skewed variable
        if feat == 'power_skew':
            # We subtract the min and add 1 to ensure there are no negative/zero values before log
            model_data[feat] = np.log(model_data[feat] - model_data[feat].min() + 1)
        
        # 2. SCALE CORRECTION: Convert continuous variables to Z-scores
        model_data[f'{feat}_z'] = (model_data[feat] - model_data[feat].mean()) / model_data[feat].std()
        model_data['age_z'] = (model_data['age'] - model_data['age'].mean()) / model_data['age'].std()
        
        try:
            # Fit the model using the standard defaults
            md = smf.mixedlm(f"{feat}_z ~ asyn_binary + age_z + gender_binary", 
                             data=model_data, groups=model_data["uid"])
            mdf = md.fit()
            print(mdf.summary())
        except Exception as e:
            print(f"Model failed for {feat}: {e}")

# %% 4. EXPLANATORY MULTIVARIABLE MODEL (ODDS RATIOS)
# with DualLogger(f"{LOG_DIR}/04_Explanatory_Multivariable_Model_{RUN_DATE}.txt"):
#     print("\n" + "="*80 + "\nEXPLANATORY MULTIVARIABLE MODEL (N=64)\n" + "="*80)
    
#     # We selected the top global and local variance features identified in 
#     # univariate testing to build an exploratory multivariable model, adjusting for age and sex.
#     # We drop predictive ML metrics (AUC/LOOCV) here to avoid circularity (data leakage).
#     forced_predictors = [
#         'power_skew_cv',         # Selected global variance feature
#         'peaks_per_sec_iqr_cv',  # Selected local variance feature
#         'age', 
#         'gender_binary'
#     ]
    
#     df_model = df.dropna(subset=forced_predictors + ['asyn_binary']).copy()

#     X = df_model[forced_predictors]
#     y = df_model['asyn_binary']

#     # Standardize predictors so Odds Ratios reflect a 1 Standard Deviation change
#     scaler = StandardScaler()
#     X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

#     # Fit the standard Logistic Regression model using statsmodels for classical statistics
#     X_sm = sm.add_constant(X_scaled)
#     final_logit = sm.Logit(y.reset_index(drop=True), X_sm).fit(disp=0)

#     # Extract metrics
#     params = final_logit.params
#     conf_or = np.exp(final_logit.conf_int())
#     conf_or.columns = ['2.5%', '97.5%']
#     odds_ratios = np.exp(params)
#     p_vals = final_logit.pvalues

#     print("Exploratory Model Odds Ratios (Per 1 SD change in CV):")
#     for feature in forced_predictors:
#         print(f"  {feature}: OR = {odds_ratios[feature]:5.2f} "
#               f"(95% CI: {conf_or.loc[feature, '2.5%']:4.2f}-{conf_or.loc[feature, '97.5%']:4.2f}), "
#               f"p = {p_vals[feature]:.4f}")

# %% SET FIGURE STYLES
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

# %% SET FIGURE STYLES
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


# %% ABSTRACT FIGURE PANELS
print("\n" + "="*80 + "\nGENERATING 1x4 COMPOSITE ABSTRACT FIGURE\n" + "="*80)

# 1. EXTRACT STATS FOR LMM PANELS
lmm_stats = {}
target_lmm_features = ['power_skew', 'med_dur_sec', 'loc_first_min_mag_mean']

for feat in target_lmm_features:
    model_data = df_long[['uid', feat, 'asyn_binary', 'age', 'gender_binary']].dropna().copy()
    
    if feat == 'power_skew':
        model_data[feat] = np.log(model_data[feat] - model_data[feat].min() + 1)
        
    model_data[f'{feat}_z'] = (model_data[feat] - model_data[feat].mean()) / model_data[feat].std()
    model_data['age_z'] = (model_data['age'] - model_data['age'].mean()) / model_data['age'].std()
    
    md = smf.mixedlm(f"{feat}_z ~ asyn_binary + age_z + gender_binary", 
                     data=model_data, groups=model_data["uid"])
    mdf = md.fit(disp=False)
    lmm_stats[feat] = {'beta': mdf.params['asyn_binary'], 'p': mdf.pvalues['asyn_binary']}

# 2. CALCULATE STATS FOR CV PANEL
target_cv = 'peaks_per_sec_iqr_cv'
neg = df[df['asyn_binary'] == 0][target_cv].dropna()
pos = df[df['asyn_binary'] == 1][target_cv].dropna()
u_stat, p_val_cv = stats.mannwhitneyu(neg, pos, alternative='two-sided')

# 3. CREATE THE 1x4 FIGURE GRID
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

# Configuration for the 4 panels
panels = [
    {
        'col': target_cv, 
        'title': 'A.', 
        'ylabel': 'peaks per second IQR (CV)', 
        'stat_text': f"U = {u_stat:.0f}\np {format_p_val(p_val_cv)}"
    },
    {
        'col': 'power_skew_mean', 
        'title': 'B.', 
        'ylabel': 'power skew', 
        'stat_text': f"β = {lmm_stats['power_skew']['beta']:.2f}\np {format_p_val(lmm_stats['power_skew']['p'])}"
    },
    {
        'col': 'med_dur_sec_mean', 
        'title': 'C.', 
        'ylabel': 'median duration (s)', 
        'stat_text': f"β = {lmm_stats['med_dur_sec']['beta']:.2f}\np {format_p_val(lmm_stats['med_dur_sec']['p'])}"
    },
    {
        'col': 'loc_first_min_mag_mean_mean', 
        'title': 'D.', 
        'ylabel': 'location first min mag mean', 
        'stat_text': f"β = {lmm_stats['loc_first_min_mag_mean']['beta']:.2f}\np {format_p_val(lmm_stats['loc_first_min_mag_mean']['p'])}"
    }
]

for ax, config in zip(axes, panels):
    # Background boxplot
    sns.boxplot(
        x='asyn_binary', y=config['col'], data=df, order=[0, 1], palette=asyn_colors, 
        showfliers=False, width=0.4, linewidth=3, ax=ax, zorder=1, fill=False
    )
    # Foreground stripplot
    sns.stripplot(
        x='asyn_binary', y=config['col'], data=df, hue='asyn_binary', legend=False,
        order=[0, 1], palette=asyn_colors, alpha=1, size=5, 
        linewidth=1, edgecolor='gray', jitter=0.1, ax=ax, zorder=5
    )

    style_boxplot_axes(ax)
    
    # Set title as standalone letter with period, aligned to the left
    ax.set_title(config['title'], fontweight='bold', fontsize=14, loc='left', pad=15)
    
    # Set the variable name (without underscores) as the Y-axis label, remove X-axis label
    ax.set_xlabel('') 
    ax.set_ylabel(config['ylabel'], fontsize=11, color='#333333')
    
    # Set X-axis ticks
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['α-Syn-', 'α-Syn+'])
    
    # Add 18% headroom to Y-axis so data points don't overlap the text
    current_ylim = ax.get_ylim()
    ax.set_ylim(current_ylim[0], current_ylim[1] * 1.18)
    
    # Add statistical annotation
    ax.text(0.5, 0.96, config['stat_text'], 
            ha='center', va='top', transform=ax.transAxes, fontsize=10, color='#333333')

plt.tight_layout(w_pad=3.0)

save_fig_element(fig, f"ADPD_Abstract_1x4_Grid_{RUN_DATE}.pdf")
plt.show()
# %%
