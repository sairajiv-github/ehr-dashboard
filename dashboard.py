"""
BITS F464 – Machine Learning | Assignment 2
Automated ML Pipeline Dashboard for Clinical Prediction under Temporal Shift

Team: [FILL YOUR TEAM NUMBER HERE]
Members: [FILL MEMBER NAMES HERE]

Run with:  streamlit run dashboard.py
           (keep all CSV files in the same folder as this script, or set DATA_DIR below)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from scipy import stats

from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)

warnings.filterwarnings('ignore')

# ── CONFIGURATION ──────────────────────────────────────────────────────────────
# Set DATA_DIR to the folder where all your CSV files are kept.
# If the CSVs are in the same folder as this script, leave it as "./"
DATA_DIR         = "./"
CUTOFF_DATE      = pd.Timestamp('2020-01-01')
RANDOM_SEED      = 42
TOP_N_CONDITIONS = 10
TEAM_NAME        = "Team XX"   # ← CHANGE THIS to your team number

st.set_page_config(
    page_title="BITS F464 – EHR ML Pipeline",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 12px; padding: 18px; color: white;
    text-align: center; margin: 6px 0;
}
.metric-value { font-size: 2.2rem; font-weight: 800; margin: 0; }
.metric-label { font-size: 0.85rem; opacity: 0.9; margin: 0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (cached so it only runs once)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_all_data():
    def lcsv(fname, **kw):
        path = os.path.join(DATA_DIR, fname)
        return pd.read_csv(path, on_bad_lines='skip', low_memory=False, **kw)

    def lcsv_opt(fname, **kw):
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            return None
        return pd.read_csv(path, on_bad_lines='skip', low_memory=False, **kw)

    patients      = lcsv('patients.csv')
    encounters    = lcsv_opt('encounters.csv')
    conditions    = lcsv('conditions.csv')
    observations  = lcsv_opt('observations.csv')
    medications   = lcsv_opt('medications.csv')
    allergies     = lcsv_opt('allergies.csv')
    immunizations = lcsv('immunizations.csv')
    procedures    = lcsv_opt('procedures.csv')

    # ── Clean conditions (DD-MM-YYYY dates + unnamed cols) ────────────────────
    unnamed = [c for c in conditions.columns if 'Unnamed' in str(c)]
    conditions.drop(columns=unnamed, inplace=True)
    conditions['START'] = pd.to_datetime(
        conditions['START'], format='%d-%m-%Y', errors='coerce'
    )

    # ── Parse encounters (optional) ───────────────────────────────────────────
    if encounters is not None:
        encounters['START'] = pd.to_datetime(
            encounters['START'], utc=True, errors='coerce'
        )
        encounters['START'] = encounters['START'].dt.tz_convert(None)

    # ── Aggregate observations → per-patient mean + variance (optional) ───────
    if observations is not None:
        obs_num = observations[observations['TYPE'] == 'numeric'].copy()
        obs_num['VALUE'] = pd.to_numeric(obs_num['VALUE'], errors='coerce')
        obs_num.dropna(subset=['VALUE', 'PATIENT', 'DESCRIPTION'], inplace=True)
        top_obs = obs_num['DESCRIPTION'].value_counts().head(25).index
        obs_num = obs_num[obs_num['DESCRIPTION'].isin(top_obs)]
        obs_mean = obs_num.groupby(['PATIENT', 'DESCRIPTION'])['VALUE'].mean().unstack()
        obs_var  = obs_num.groupby(['PATIENT', 'DESCRIPTION'])['VALUE'].var().unstack()
        obs_mean.columns = [f'obs_mean_{c}' for c in obs_mean.columns]
        obs_var.columns  = [f'obs_var_{c}'  for c in obs_var.columns]
        obs_features = (
            obs_mean.join(obs_var, how='outer')
            .reset_index()
            .rename(columns={'PATIENT': 'Id'})
        )
    else:
        obs_features = None

    # ── Auxiliary per-patient counts ──────────────────────────────────────────
    med_count   = medications.groupby('PATIENT').size().reset_index(name='med_count').rename(columns={'PATIENT': 'Id'}) if medications is not None else None
    allergy_cnt = allergies.groupby('PATIENT').size().reset_index(name='allergy_count').rename(columns={'PATIENT': 'Id'}) if allergies is not None else None
    immun_cnt   = immunizations.groupby('PATIENT').size().reset_index(name='immunization_count').rename(columns={'PATIENT': 'Id'})
    proc_cnt    = procedures.groupby('PATIENT').size().reset_index(name='procedure_count').rename(columns={'PATIENT': 'Id'}) if procedures is not None else None
    enc_agg     = encounters.groupby('PATIENT').agg(
        encounter_count    = ('Id', 'count'),
        mean_encounter_cost= ('TOTAL_CLAIM_COST', 'mean'),
        enc_class_mode     = ('ENCOUNTERCLASS', lambda x: x.mode()[0] if len(x) else np.nan)
    ).reset_index().rename(columns={'PATIENT': 'Id'}) if encounters is not None else None

    # ── Define classification target ──────────────────────────────────────────
    top_conds = conditions['DESCRIPTION'].value_counts().head(TOP_N_CONDITIONS).index.tolist()
    cond_filt = conditions[conditions['DESCRIPTION'].isin(top_conds)]
    patient_target = (
        cond_filt.groupby('PATIENT')['DESCRIPTION']
        .agg(lambda x: x.value_counts().idxmax())
        .reset_index()
        .rename(columns={'PATIENT': 'Id', 'DESCRIPTION': 'TARGET'})
    )

    # ── Build base patient feature dataframe ──────────────────────────────────
    df = patients[['Id', 'BIRTHDATE', 'GENDER', 'RACE', 'ETHNICITY',
                   'HEALTHCARE_EXPENSES', 'HEALTHCARE_COVERAGE', 'INCOME']].copy()
    df['BIRTHDATE'] = pd.to_datetime(df['BIRTHDATE'], errors='coerce')
    df['AGE'] = (pd.Timestamp('2025-01-01') - df['BIRTHDATE']).dt.days / 365.25
    df.drop(columns=['BIRTHDATE'], inplace=True)

    for aux in [med_count, allergy_cnt, immun_cnt, proc_cnt, enc_agg, obs_features]:
        if aux is not None:
            df = df.merge(aux, on='Id', how='left')
    df = df.merge(patient_target, on='Id', how='inner')

    # ── Temporal split: use encounter date if available, else condition date ───
    if encounters is not None:
        first_enc = (
            encounters.groupby('PATIENT')['START'].min()
            .reset_index()
            .rename(columns={'PATIENT': 'Id', 'START': 'FIRST_ENC'})
        )
    else:
        first_enc = (
            conditions.groupby('PATIENT')['START'].min()
            .reset_index()
            .rename(columns={'PATIENT': 'Id', 'START': 'FIRST_ENC'})
        )
    df = df.merge(first_enc, on='Id', how='left')

    dataset1 = df[df['FIRST_ENC'] <  CUTOFF_DATE].drop(columns=['FIRST_ENC', 'Id']).copy()
    dataset2 = df[df['FIRST_ENC'] >= CUTOFF_DATE].drop(columns=['FIRST_ENC', 'Id']).copy()

    # ── One-hot encode categoricals ───────────────────────────────────────────
    cat_cols = ['GENDER', 'RACE', 'ETHNICITY', 'enc_class_mode']
    dataset1 = pd.get_dummies(dataset1, columns=[c for c in cat_cols if c in dataset1.columns])
    dataset2 = pd.get_dummies(dataset2, columns=[c for c in cat_cols if c in dataset2.columns])
    dataset1, dataset2 = dataset1.align(dataset2, join='outer', axis=1, fill_value=0)

    # ── Label-encode target ───────────────────────────────────────────────────
    le = LabelEncoder()
    le.fit(pd.concat([dataset1['TARGET'], dataset2['TARGET']]))
    dataset1['TARGET_ENC'] = le.transform(dataset1['TARGET'])
    dataset2['TARGET_ENC'] = le.transform(dataset2['TARGET'])

    # ── Impute missing values ─────────────────────────────────────────────────
    TARGET_COLS = ['TARGET', 'TARGET_ENC']
    for dset in [dataset1, dataset2]:
        num_c = dset.select_dtypes(include=[np.number]).columns
        imp   = SimpleImputer(strategy='median')
        dset[num_c] = imp.fit_transform(dset[num_c])

    # ── Scale features (fit on D1 only) ──────────────────────────────────────
    feature_cols = [c for c in dataset1.columns if c not in TARGET_COLS]
    scaler = StandardScaler()
    d1s = dataset1.copy()
    d2s = dataset2.copy()
    d1s[feature_cols] = scaler.fit_transform(dataset1[feature_cols])
    d2s[feature_cols] = scaler.transform(dataset2[feature_cols])

    # ── Train / test splits ───────────────────────────────────────────────────
    X_d1 = d1s[feature_cols].values;  y_d1 = d1s['TARGET_ENC'].values
    X_d2 = d2s[feature_cols].values;  y_d2 = d2s['TARGET_ENC'].values

    X1tr, X1te, y1tr, y1te = train_test_split(
        X_d1, y_d1, test_size=0.2, random_state=RANDOM_SEED, stratify=y_d1
    )
    try:
        X2tr, X2te, y2tr, y2te = train_test_split(
            X_d2, y_d2, test_size=0.2, random_state=RANDOM_SEED, stratify=y_d2
        )
    except ValueError:
        X2tr, X2te, y2tr, y2te = train_test_split(
            X_d2, y_d2, test_size=0.2, random_state=RANDOM_SEED
        )

    return {
        'dataset1': dataset1, 'dataset2': dataset2,
        'd1s': d1s, 'd2s': d2s,
        'X1tr': X1tr, 'X1te': X1te, 'y1tr': y1tr, 'y1te': y1te,
        'X2tr': X2tr, 'X2te': X2te, 'y2tr': y2tr, 'y2te': y2te,
        'feature_cols': feature_cols, 'le': le,
        'top_conditions': top_conds,
        'raw': {
            'patients': patients,
            'conditions': conditions,
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING  (cached so it only trains once)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def train_all_models(X1tr, y1tr, X2tr, y2tr):
    # ── Original models (trained on D1) ───────────────────────────────────────
    models = {
        'Decision Tree':  DecisionTreeClassifier(max_depth=8, min_samples_split=10, random_state=RANDOM_SEED),
        'SVM':            SVC(kernel='rbf', C=1.0, probability=True, random_state=RANDOM_SEED),
        'Neural Network': MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                                        early_stopping=True, random_state=RANDOM_SEED)
    }
    for m in models.values():
        m.fit(X1tr, y1tr)

    # ── Continual learning models ─────────────────────────────────────────────
    X_comb = np.vstack([X1tr, X2tr])
    y_comb = np.hstack([y1tr, y2tr])

    dt_cl = DecisionTreeClassifier(max_depth=8, min_samples_split=10, random_state=RANDOM_SEED)
    dt_cl.fit(X_comb, y_comb)

    mlp_cl = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=50,
                            warm_start=True, early_stopping=True, random_state=RANDOM_SEED)
    mlp_cl.fit(X1tr, y1tr)
    mlp_cl.fit(X2tr, y2tr)

    svm_cl = SVC(kernel='rbf', C=1.0, probability=True, random_state=RANDOM_SEED)
    svm_cl.fit(X_comb, y_comb)

    cl_models = {
        'DT (Continual)':   dt_cl,
        'MLP (Fine-tuned)': mlp_cl,
        'SVM (Continual)':  svm_cl
    }
    return models, cl_models


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: evaluate a model
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, X, y, le):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)
    n_cls  = len(np.unique(y))
    auc    = (roc_auc_score(y, y_prob, multi_class='ovr', average='weighted')
              if n_cls > 2 else roc_auc_score(y, y_prob[:, 1]))
    return {
        'Accuracy':  round(accuracy_score(y, y_pred), 4),
        'Precision': round(precision_score(y, y_pred, average='weighted', zero_division=0), 4),
        'Recall':    round(recall_score(y, y_pred, average='weighted', zero_division=0), 4),
        'F1':        round(f1_score(y, y_pred, average='weighted', zero_division=0), 4),
        'AUC':       round(auc, 4)
    }


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/en/thumb/d/d3/BITS_Pilani-Logo.svg/200px-BITS_Pilani-Logo.svg.png",
    width=120
)
st.sidebar.markdown("## 🏥 EHR ML Pipeline")
st.sidebar.markdown(f"**BITS F464 – Machine Learning**  \nAssignment 2 | {TEAM_NAME}")
st.sidebar.divider()

page = st.sidebar.radio("Navigate", [
    "📊 Overview & EDA",
    "🔬 Model Performance",
    "📈 ROC Curves",
    "🌊 Data Drift Analysis",
    "🔄 Continual Learning",
    "🌲 Feature Importance"
])

st.sidebar.divider()
st.sidebar.markdown(f"**Temporal Cutoff:** `{CUTOFF_DATE.date()}`")
st.sidebar.markdown(f"**Top-N Conditions:** `{TOP_N_CONDITIONS}`")
st.sidebar.markdown(f"**Random Seed:** `{RANDOM_SEED}`")


# ─────────────────────────────────────────────────────────────────────────────
# LOAD & TRAIN
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner("⏳ Loading and preprocessing all EHR tables… (first run ~60s)"):
    data = load_all_data()

d1s          = data['d1s'];          d2s          = data['d2s']
X1tr         = data['X1tr'];         X1te         = data['X1te']
y1tr         = data['y1tr'];         y1te         = data['y1te']
X2tr         = data['X2tr'];         X2te         = data['X2te']
y2tr         = data['y2tr'];         y2te         = data['y2te']
le           = data['le'];           feature_cols = data['feature_cols']
dataset1     = data['dataset1'];     dataset2     = data['dataset2']

with st.spinner("🤖 Training models… (first run ~30s)"):
    models, cl_models = train_all_models(X1tr, y1tr, X2tr, y2tr)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: OVERVIEW & EDA
# ─────────────────────────────────────────────────────────────────────────────

if page == "📊 Overview & EDA":
    st.title("📊 Dataset Overview & Exploratory Data Analysis")
    st.markdown(f"> *BITS F464 – Assignment 2 | {TEAM_NAME}*")

    # Top-level metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📋 Total Patients (labelled)", f"{len(dataset1) + len(dataset2):,}")
    c2.metric("📅 Dataset 1 – Historical",    f"{len(dataset1):,}", f"< {CUTOFF_DATE.date()}")
    c3.metric("📅 Dataset 2 – Current",        f"{len(dataset2):,}", f"≥ {CUTOFF_DATE.date()}")
    c4.metric("🎯 Classes",                    f"{len(le.classes_)}", "conditions")

    st.divider()

    # Class distribution
    st.subheader("Class Distribution")
    col_a, col_b = st.columns(2)
    for col, dset, label, pal in [
        (col_a, dataset1, "Dataset 1 – Historical", "Blues_r"),
        (col_b, dataset2, "Dataset 2 – Current",    "Oranges_r"),
    ]:
        with col:
            st.markdown(f"**{label}**")
            dist = dset['TARGET'].value_counts().reset_index()
            dist.columns = ['Condition', 'Count']
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(dist['Condition'], dist['Count'],
                    color=sns.color_palette(pal, len(dist)))
            ax.set_xlabel('Count')
            ax.set_title(label)
            plt.tight_layout()
            st.pyplot(fig);  plt.close()

    st.divider()

    # Feature distributions D1 vs D2
    st.subheader("Feature Distributions: D1 vs D2")
    core_cols = [c for c in
                 ['AGE', 'HEALTHCARE_EXPENSES', 'HEALTHCARE_COVERAGE', 'INCOME',
                  'encounter_count', 'med_count', 'procedure_count', 'allergy_count']
                 if c in d1s.columns]

    n_cols = 4
    n_rows = (len(core_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3.5))
    axes = axes.flatten()
    for i, col in enumerate(core_cols):
        axes[i].hist(d1s[col].dropna(), bins=30, alpha=0.6, color='steelblue', label='D1')
        axes[i].hist(d2s[col].dropna(), bins=30, alpha=0.6, color='coral',     label='D2')
        axes[i].set_title(col, fontsize=10)
        axes[i].legend(fontsize=8)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle('Feature Distributions: D1 vs D2', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig);  plt.close()

    st.divider()

    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    tab_c1, tab_c2 = st.tabs(["Dataset 1", "Dataset 2"])
    for tab, dset, lbl in [(tab_c1, d1s, "D1"), (tab_c2, d2s, "D2")]:
        with tab:
            corr_cols = core_cols + ['TARGET_ENC']
            corr_cols = [c for c in corr_cols if c in dset.columns]
            corr = dset[corr_cols].corr()
            fig, ax = plt.subplots(figsize=(10, 7))
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, ax=ax, annot=True, fmt='.2f',
                        cmap='coolwarm', center=0, linewidths=0.5, annot_kws={'size': 8})
            ax.set_title(f'Correlation Matrix – {lbl}', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig);  plt.close()

    st.divider()

    # Descriptive statistics
    st.subheader("Descriptive Statistics")
    tab1, tab2 = st.tabs(["Dataset 1", "Dataset 2"])
    with tab1:
        st.dataframe(d1s[core_cols].describe().round(3))
    with tab2:
        st.dataframe(d2s[core_cols].describe().round(3))


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────

elif page == "🔬 Model Performance":
    st.title("🔬 Model Training & Cross-Dataset Evaluation")

    results = []
    for name, model in models.items():
        r1 = evaluate_model(model, X1te, y1te, le)
        r1.update({'Model': name, 'Eval Set': 'D1-Test'})
        r2 = evaluate_model(model, X2te, y2te, le)
        r2.update({'Model': name, 'Eval Set': 'D2-Test'})
        results += [r1, r2]

    res_df = pd.DataFrame(results)[['Model', 'Eval Set', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC']]

    st.subheader("Performance Summary Table")
    st.dataframe(
        res_df.style
        .background_gradient(cmap='YlGn', subset=['Accuracy', 'F1', 'AUC'])
        .format("{:.4f}", subset=['Accuracy', 'Precision', 'Recall', 'F1', 'AUC'])
    )

    st.divider()

    # Metric bar chart (interactive)
    st.subheader("Metric Comparison: D1-Test vs D2-Test")
    chosen_metric = st.selectbox("Select metric", ['Accuracy', 'F1', 'AUC', 'Precision', 'Recall'])
    pivot = res_df.pivot(index='Model', columns='Eval Set', values=chosen_metric)
    fig, ax = plt.subplots(figsize=(9, 4))
    pivot.plot(kind='bar', ax=ax, color=['steelblue', 'coral'],
               edgecolor='black', rot=0, width=0.6)
    ax.set_title(f'{chosen_metric}: D1-Test vs D2-Test', fontweight='bold')
    ax.set_ylim(0, 1.1);  ax.set_ylabel(chosen_metric)
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.3f}',
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig);  plt.close()

    st.divider()

    # Confusion matrices
    st.subheader("Confusion Matrices")
    model_choice = st.selectbox("Select model", list(models.keys()))
    eval_choice  = st.radio("Evaluation set", ["D1-Test", "D2-Test"], horizontal=True)

    X_eval = X1te if eval_choice == "D1-Test" else X2te
    y_eval = y1te if eval_choice == "D1-Test" else y2te
    y_pred = models[model_choice].predict(X_eval)
    cm     = confusion_matrix(y_eval, y_pred)
    class_labels = [c[:18] for c in le.classes_]

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=class_labels, yticklabels=class_labels)
    ax.set_xlabel('Predicted');  ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix – {model_choice} ({eval_choice})', fontweight='bold')
    plt.xticks(rotation=30, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig);  plt.close()

    with st.expander("📋 Detailed Classification Report"):
        st.text(classification_report(y_eval, y_pred,
                                      target_names=le.classes_, zero_division=0))

    st.divider()

    # Bias-variance: Decision Tree depth sweep
    st.subheader("Bias-Variance Analysis – Decision Tree Depth Sweep")
    depths = list(range(1, 16))
    tr_sc, te_d1, te_d2 = [], [], []
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_SEED)
        dt.fit(X1tr, y1tr)
        tr_sc.append(accuracy_score(y1tr, dt.predict(X1tr)))
        te_d1.append(accuracy_score(y1te, dt.predict(X1te)))
        te_d2.append(accuracy_score(y2te, dt.predict(X2te)))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(depths, tr_sc, 'b-o',  label='Train (D1)',               linewidth=2)
    ax.plot(depths, te_d1, 'g-s',  label='Test  (D1)',               linewidth=2)
    ax.plot(depths, te_d2, 'r--^', label='Test (D2) – temporal shift', linewidth=2)
    ax.axvline(8, color='gray', linestyle=':', label='depth=8 (selected)')
    ax.set_xlabel('Tree Max Depth');  ax.set_ylabel('Accuracy')
    ax.set_title('Decision Tree: Bias-Variance Tradeoff', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig);  plt.close()

    st.divider()

    # Temporal shift summary
    st.subheader("Temporal Shift Impact Summary")
    shift_rows = []
    for name in res_df['Model'].unique():
        d1_acc = res_df[(res_df['Model'] == name) & (res_df['Eval Set'] == 'D1-Test')]['Accuracy'].values[0]
        d2_acc = res_df[(res_df['Model'] == name) & (res_df['Eval Set'] == 'D2-Test')]['Accuracy'].values[0]
        shift_rows.append({'Model': name, 'D1-Test Acc': d1_acc, 'D2-Test Acc': d2_acc,
                           'Drop': round(d1_acc - d2_acc, 4)})
    shift_df = pd.DataFrame(shift_rows)
    st.dataframe(
        shift_df.style
        .background_gradient(cmap='RdYlGn_r', subset=['Drop'])
        .format("{:.4f}", subset=['D1-Test Acc', 'D2-Test Acc', 'Drop'])
    )
    st.info("A positive drop means the model generalises less well to the newer data — expected under temporal distribution shift.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ROC CURVES  (new)
# ─────────────────────────────────────────────────────────────────────────────

elif page == "📈 ROC Curves":
    st.title("📈 ROC Curves – All Models × Both Test Sets")

    st.markdown("""
    ROC curves are plotted for each model evaluated on **D1-Test** (solid lines)
    and **D2-Test** (dashed lines). For the multi-class case, the **micro-average**
    curve aggregates all class-level ROC curves into one representative curve.
    The coloured per-class curves show individual class separability.
    """)

    n_classes   = len(le.classes_)
    eval_sets   = [("D1-Test", X1te, y1te, "-"), ("D2-Test", X2te, y2te, "--")]
    class_colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

    # ── One row per model ─────────────────────────────────────────────────────
    for model_name, model in models.items():
        st.subheader(f"{model_name}")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for ax, (ds_label, X_eval, y_eval, ls) in zip(axes, eval_sets):
            y_prob = model.predict_proba(X_eval)
            y_bin  = label_binarize(y_eval, classes=list(range(n_classes)))

            # Per-class ROC
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                auc_score   = roc_auc_score(y_bin[:, i], y_prob[:, i])
                ax.plot(fpr, tpr, color=class_colors[i], linewidth=1.2, alpha=0.7,
                        label=f"{le.classes_[i][:20]} (AUC={auc_score:.2f})")

            # Micro-average ROC
            fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), y_prob.ravel())
            micro_auc = roc_auc_score(y_bin, y_prob, average='micro')
            ax.plot(fpr_micro, tpr_micro, color='black', linewidth=2.5,
                    label=f"Micro-avg (AUC={micro_auc:.2f})")

            # Diagonal reference
            ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, alpha=0.5)

            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title(f"{model_name} – {ds_label}", fontweight='bold')
            ax.legend(fontsize=6, loc='lower right')
            ax.set_xlim(0, 1);  ax.set_ylim(0, 1.02)

        plt.tight_layout()
        st.pyplot(fig);  plt.close()
        st.divider()

    # ── Micro-AUC summary across all models and sets ─────────────────────────
    st.subheader("Micro-Average AUC Summary")
    auc_rows = []
    for model_name, model in models.items():
        for ds_label, X_eval, y_eval, _ in eval_sets:
            y_prob  = model.predict_proba(X_eval)
            y_bin   = label_binarize(y_eval, classes=list(range(n_classes)))
            auc_val = roc_auc_score(y_bin, y_prob, average='micro')
            auc_rows.append({'Model': model_name, 'Eval Set': ds_label,
                             'Micro-AUC': round(auc_val, 4)})

    auc_df = pd.DataFrame(auc_rows)
    pivot  = auc_df.pivot(index='Model', columns='Eval Set', values='Micro-AUC')

    col_left, col_right = st.columns(2)
    with col_left:
        st.dataframe(
            auc_df.style
            .background_gradient(cmap='YlGn', subset=['Micro-AUC'])
            .format("{:.4f}", subset=['Micro-AUC'])
        )
    with col_right:
        fig, ax = plt.subplots(figsize=(7, 4))
        pivot.plot(kind='bar', ax=ax, color=['steelblue', 'coral'],
                   edgecolor='black', rot=0, width=0.6)
        ax.set_title('Micro-Average AUC: D1-Test vs D2-Test', fontweight='bold')
        ax.set_ylim(0, 1.1);  ax.set_ylabel('Micro-AUC')
        for p in ax.patches:
            ax.annotate(f'{p.get_height():.3f}',
                        (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig);  plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: DATA DRIFT
# ─────────────────────────────────────────────────────────────────────────────

elif page == "🌊 Data Drift Analysis":
    st.title("🌊 Data Drift Analysis (Kolmogorov-Smirnov Test)")

    core_cols = [c for c in
                 ['AGE', 'HEALTHCARE_EXPENSES', 'HEALTHCARE_COVERAGE', 'INCOME',
                  'encounter_count', 'med_count', 'procedure_count', 'allergy_count']
                 if c in d1s.columns]

    drift_results = []
    for col in core_cols:
        s1 = d1s[col].dropna().values
        s2 = d2s[col].dropna().values
        ks_stat, p_val = stats.ks_2samp(s1, s2)
        drift_results.append({
            'Feature':        col,
            'KS Statistic':   round(ks_stat, 4),
            'p-value':        round(p_val, 6),
            'Drift Detected': p_val < 0.05
        })
    drift_df = pd.DataFrame(drift_results)

    def color_drift(val):
        return 'background-color: #ffcccc' if val else 'background-color: #ccffcc'

    st.dataframe(
        drift_df.style
        .map(color_drift, subset=['Drift Detected'])
        .background_gradient(cmap='Reds', subset=['KS Statistic'])
    )

    n_drift = drift_df['Drift Detected'].sum()
    if n_drift > 0:
        st.warning(f"⚠️ **{n_drift} of {len(drift_df)} features** show significant drift (p < 0.05). This motivates continual learning.")
    else:
        st.success("✅ No significant drift detected in core features.")

    st.divider()

    # KS statistic bar chart
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ['tomato' if d else 'steelblue' for d in drift_df['Drift Detected']]
    ax.barh(drift_df['Feature'], drift_df['KS Statistic'], color=colors)
    ax.axvline(0.1, color='red', linestyle='--', linewidth=1.5, label='Threshold (0.10)')
    ax.set_xlabel('KS Statistic')
    ax.set_title('Data Drift: KS Statistics per Feature', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig);  plt.close()

    st.divider()

    # Interactive per-feature distribution comparison
    st.subheader("Feature Distribution Comparison")
    sel_feat = st.selectbox("Select feature to compare", core_cols)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (dset, label, color) in zip(
        axes,
        [(d1s, 'Dataset 1 (Historical)', 'steelblue'),
         (d2s, 'Dataset 2 (Current)',    'coral')]
    ):
        ax.hist(dset[sel_feat].dropna(), bins=30, color=color, alpha=0.85, edgecolor='white')
        ax.set_title(f'{label}: {sel_feat}', fontweight='bold')
        ax.set_xlabel(sel_feat);  ax.set_ylabel('Frequency')
        mean_val = dset[sel_feat].mean()
        ax.axvline(mean_val, color='black', linestyle='--', label=f'Mean = {mean_val:.2f}')
        ax.legend()
    plt.tight_layout()
    st.pyplot(fig);  plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: CONTINUAL LEARNING
# ─────────────────────────────────────────────────────────────────────────────

elif page == "🔄 Continual Learning":
    st.title("🔄 Continual Learning – Temporal Adaptation")

    st.markdown("""
    **Strategy applied to each model:**
    - **Decision Tree & SVM** — Re-trained on combined D1 + D2 training data
    - **Neural Network (MLP)** — Warm-start fine-tuning: weights from D1 training
      are continued on D2 training data (`warm_start=True`)
    """)
    st.divider()

    orig_results, cl_results_list = [], []
    for name, model in models.items():
        r = evaluate_model(model, X2te, y2te, le)
        r.update({'Model': name, 'Phase': 'Original (D1 trained)'})
        orig_results.append(r)
    for name, model in cl_models.items():
        r = evaluate_model(model, X2te, y2te, le)
        r.update({'Model': name, 'Phase': 'Continual Learning'})
        cl_results_list.append(r)

    # Delta metric cards (Accuracy)
    st.subheader("Performance Change on D2-Test after Continual Learning")
    cols = st.columns(3)
    for i, (orig_row, cl_row) in enumerate(zip(orig_results, cl_results_list)):
        delta = round(cl_row['Accuracy'] - orig_row['Accuracy'], 4)
        cols[i].metric(
            label    = orig_row['Model'],
            value    = f"CL Acc: {cl_row['Accuracy']:.4f}",
            delta    = f"{'+' if delta >= 0 else ''}{delta:.4f} vs original"
        )

    st.divider()

    # Before vs after bar charts
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric in zip(axes, ['Accuracy', 'F1', 'AUC']):
        orig_vals = [r[metric] for r in orig_results]
        cl_vals   = [r[metric] for r in cl_results_list]
        x = np.arange(3);  w = 0.35
        ax.bar(x - w / 2, orig_vals, w, label='Original',           color='coral',     edgecolor='black')
        ax.bar(x + w / 2, cl_vals,   w, label='Continual Learning', color='steelblue', edgecolor='black')
        ax.set_xticks(x)
        ax.set_xticklabels([r['Model'] for r in orig_results], rotation=15, fontsize=9)
        ax.set_title(f'{metric} on D2-Test', fontweight='bold')
        ax.set_ylim(0, 1.1);  ax.legend(fontsize=8)
        for j, v in enumerate(orig_vals):
            ax.text(j - w / 2, v + 0.01, f'{v:.3f}', ha='center', fontsize=7)
        for j, v in enumerate(cl_vals):
            ax.text(j + w / 2, v + 0.01, f'{v:.3f}', ha='center', fontsize=7)

    plt.suptitle('Continual Learning vs Original – D2-Test', fontsize=12, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig);  plt.close()

    st.divider()
    st.subheader("Interpretation")
    st.markdown("""
    | Insight | Details |
    |---|---|
    | **Temporal shift** | Models trained on historical data degrade on current data due to distribution change |
    | **Fine-tuning benefit** | Continual learning recovers performance by adapting to new data patterns |
    | **Neural Network** | MLP benefits from warm-start fine-tuning via gradual weight updates |
    | **SVM / DT** | Re-trained on combined dataset — effectively increases training set size |
    | **Healthcare implication** | Clinical models must be periodically updated as patient populations evolve |
    """)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────

elif page == "🌲 Feature Importance":
    st.title("🌲 Feature Importance & Model Interpretation")

    dt_model    = models['Decision Tree']
    importances = pd.Series(dt_model.feature_importances_, index=feature_cols)
    top_n       = st.slider("Show top-N features", 10, 40, 20)
    top_feats   = importances.nlargest(top_n)

    fig, ax = plt.subplots(figsize=(10, top_n * 0.35 + 2))
    top_feats.sort_values().plot(kind='barh', ax=ax, color='steelblue', edgecolor='black')
    ax.set_xlabel('Feature Importance (Gini impurity reduction)')
    ax.set_title(f'Top-{top_n} Feature Importances – Decision Tree', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig);  plt.close()

    st.divider()
    st.subheader("Decision Tree Visualization (depth ≤ 4)")
    dt_vis = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_SEED)
    dt_vis.fit(X1tr, y1tr)
    fig, ax = plt.subplots(figsize=(22, 8))
    plot_tree(dt_vis, ax=ax, feature_names=feature_cols,
              class_names=[c[:15] for c in le.classes_],
              filled=True, fontsize=7, max_depth=3, impurity=False, proportion=True)
    ax.set_title('Decision Tree (depth=4) trained on Dataset 1', fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig);  plt.close()

    st.divider()
    st.subheader("Feature Importance Table")
    imp_df = pd.DataFrame({
        'Feature':    top_feats.index,
        'Importance': top_feats.values
    }).reset_index(drop=True)
    st.dataframe(
        imp_df.style.background_gradient(cmap='Blues', subset=['Importance'])
               .format("{:.6f}", subset=['Importance'])
    )


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.divider()
st.markdown(
    f"<center><small>BITS F464 Machine Learning – Assignment 2 | "
    f"BITS Pilani Hyderabad Campus | 2025-26 | {TEAM_NAME}</small></center>",
    unsafe_allow_html=True
)
