"""
Explainable ML dashboard: vaginal metabolomic profiles during pregnancy and puerperium.

Interactive companion to the notebook `vaginal_metabolomics_xai.ipynb`.
Data: Data Sheet 1 of Severgnini et al., Front Cell Infect Microbiol 2022;12:838405.

Run:  streamlit run app.py
Research / educational demo only. NOT a diagnostic tool.
"""
import io
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import streamlit as st
from scipy import stats
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Constants (identical to the notebook)
# --------------------------------------------------------------------------- #
SEED = 42
CLASSES = ["T1", "T2", "T3", "T4"]
STAGE_NAMES = {"T1": "T1 (1st trimester)", "T2": "T2 (2nd trimester)",
               "T3": "T3 (3rd trimester)", "T4": "T4 (puerperium)"}
N_SPLITS = 5
META_COLS = ["sample", "woman", "time point"]
DEFAULT_FILE = Path(__file__).parent / "Data Sheet 1.xlsx"

POS_CORE, NEG_CORE = ["Lactate", "Leucine", "Valine"], ["Putrescine", "Butyrate", "Acetate"]
POS_EXT, NEG_EXT = POS_CORE + ["Isoleucine"], NEG_CORE + ["Formate", "Propionate"]
ALCOHOLS = ["Methanol", "Ethanol", "Isopropanol"]
DEFAULT_MANUAL = ["Lactate", "Leucine", "Valine", "Isoleucine", "Putrescine", "Butyrate",
                  "Acetate", "Formate", "Fumarate", "Uridine", "Sarcosine"]

st.set_page_config(page_title="Vaginal Metabolome XAI", page_icon="🧬", layout="wide")


# --------------------------------------------------------------------------- #
# Data loading and preparation
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading data...")
def load_data(file_bytes: bytes):
    """Read Data Sheet 1, strip ppm suffixes, drop miscarriage rows, log10-transform."""
    raw = pd.read_excel(io.BytesIO(file_bytes))
    missing = [c for c in META_COLS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing expected column(s): {missing}. "
                         f"Found: {list(raw.columns[:6])} ...")
    ppm_map = {c: re.sub(r"-\d+\.\d+$", "", c) for c in raw.columns if c not in META_COLS}
    df = raw.rename(columns=ppm_map)
    metabolites = list(ppm_map.values())
    if len(set(metabolites)) != len(metabolites):
        raise ValueError("Duplicate metabolite names after removing ppm suffixes.")
    data = df[df["time point"].isin(CLASSES)].reset_index(drop=True)
    vals = data[metabolites].apply(pd.to_numeric, errors="coerce")
    if vals.isnull().any().any():
        raise ValueError("Missing or non-numeric metabolite values found.")
    if (vals <= 0).any().any():
        raise ValueError("Non-positive concentrations found; log10 transform not possible.")
    X_all = np.log10(vals)
    y = data["time point"].map({c: i for i, c in enumerate(CLASSES)}).values
    n_misc = int((~df["time point"].isin(CLASSES)).sum())
    return data, X_all, y, metabolites, ppm_map, n_misc


def resolve(names, metabolites):
    """Case-insensitive lookup of metabolite names; returns (found, missing)."""
    lookup = {m.lower(): m for m in metabolites}
    found = [lookup[n.lower()] for n in names if n.lower() in lookup]
    missing = [n for n in names if n.lower() not in lookup]
    return found, missing


# --------------------------------------------------------------------------- #
# Models and validation
# --------------------------------------------------------------------------- #
def get_models():
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, random_state=SEED)),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=1, class_weight="balanced",
            n_jobs=-1, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="mlogloss", n_jobs=-1,
            random_state=SEED, verbosity=0),
    }


def make_cv(rep, grouped=True):
    if grouped:
        return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep)
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep)


def evaluate(model, X, y, groups, grouped, n_repeats):
    n_classes = len(np.unique(y))
    rows, oof_all = [], []
    for rep in range(n_repeats):
        proba = cross_val_predict(clone(model), X, y, groups=groups if grouped else None,
                                  cv=make_cv(rep, grouped), method="predict_proba")
        pred = proba.argmax(1)
        auc = (roc_auc_score(y, proba[:, 1]) if n_classes == 2
               else roc_auc_score(y, proba, multi_class="ovr", average="macro"))
        rows.append(dict(accuracy=accuracy_score(y, pred),
                         balanced_acc=balanced_accuracy_score(y, pred),
                         macro_f1=f1_score(y, pred, average="macro"), auc=auc))
        oof_all.append(proba)
    return pd.DataFrame(rows), np.mean(oof_all, axis=0)


def fmt(res):
    return {k: f"{v.mean():.3f} ± {v.std():.3f}" for k, v in res.items()}


@st.cache_data(show_spinner="Running woman-grouped cross-validation (this can take a minute)...")
def run_cv(X, y, groups, n_repeats, include_naive):
    out = {"four": {}, "oof": {}, "binary": {}, "leak": None}
    y_bin = (y == 3).astype(int)
    for name, m in get_models().items():
        res, proba = evaluate(m, X.values, y, groups, True, n_repeats)
        out["four"][name], out["oof"][name] = res, proba
        res_b, _ = evaluate(m, X.values, y_bin, groups, True, n_repeats)
        out["binary"][name] = res_b
    if include_naive:
        rows = []
        for name in ["Logistic regression", "Random Forest", "XGBoost"]:
            naive, _ = evaluate(get_models()[name], X.values, y, groups, False, n_repeats)
            g = out["four"][name]
            rows.append({"Model": name,
                         "Balanced acc. (naive CV)": round(naive.balanced_acc.mean(), 3),
                         "Balanced acc. (grouped CV)": round(g.balanced_acc.mean(), 3),
                         "Macro-F1 (naive CV)": round(naive.macro_f1.mean(), 3),
                         "Macro-F1 (grouped CV)": round(g.macro_f1.mean(), 3)})
        out["leak"] = pd.DataFrame(rows).set_index("Model")
    return out


# --------------------------------------------------------------------------- #
# Explainability
# --------------------------------------------------------------------------- #
def shap_by_class(sv, n_classes):
    """Return array (n, p, K) for both old (list) and new (ndarray) SHAP output."""
    if isinstance(sv, list):
        return np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    return sv if sv.ndim == 3 else sv[..., None]


@st.cache_data(show_spinner="Computing out-of-fold SHAP values...")
def oof_shap(X, y, groups):
    K = len(CLASSES)
    out = np.zeros((len(X), X.shape[1], K))
    for tr, te in make_cv(0, True).split(X, y, groups):
        rf = clone(get_models()["Random Forest"]).fit(X.values[tr], y[tr])
        out[te] = shap_by_class(shap.TreeExplainer(rf).shap_values(X.iloc[te]), K)
    return out


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.clip(np.minimum.accumulate(ranked[::-1])[::-1], 0, 1)
    out = np.empty(n)
    out[order] = q
    return out


@st.cache_data
def paired_t3_t4(data, X_all, metabolites):
    d = X_all.copy()
    d["woman"], d["tp"] = data["woman"].values, data["time point"].values
    t3 = d[d.tp == "T3"].set_index("woman")[metabolites]
    t4 = d[d.tp == "T4"].set_index("woman")[metabolites]
    common = t3.index.intersection(t4.index)
    rows = []
    for m in metabolites:
        a, b = t3.loc[common, m], t4.loc[common, m]
        try:
            p = stats.wilcoxon(b, a).pvalue
        except ValueError:
            p = 1.0
        rows.append({"Metabolite": m, "Median log10 change (T4 vs T3)": (b - a).median(), "p": p})
    tbl = pd.DataFrame(rows)
    tbl["q (BH-FDR)"] = bh_adjust(tbl["p"])
    return tbl.sort_values("p").reset_index(drop=True), len(common)


# --------------------------------------------------------------------------- #
# VMHI
# --------------------------------------------------------------------------- #
def vmhi_frame(X_all, sets):
    Z = pd.DataFrame(StandardScaler().fit_transform(X_all), columns=X_all.columns, index=X_all.index)
    return pd.DataFrame({
        "VMHI_core": Z[sets["core"][0]].mean(axis=1) - Z[sets["core"][1]].mean(axis=1),
        "VMHI_ext": Z[sets["ext"][0]].mean(axis=1) - Z[sets["ext"][1]].mean(axis=1)})


def vmhi_single(x_full, X_all, sets):
    mu, sd = X_all.mean(), X_all.std(ddof=0)
    z = (x_full - mu) / sd
    return {"VMHI_core": z[sets["core"][0]].mean() - z[sets["core"][1]].mean(),
            "VMHI_ext": z[sets["ext"][0]].mean() - z[sets["ext"][1]].mean()}


@st.cache_data(show_spinner="Bootstrapping woman-level confidence intervals...")
def vmhi_auc_table(scores, y_bin, groups, n_boot=2000):
    rng = np.random.default_rng(SEED)
    women = np.unique(groups)
    idx_by_w = {w: np.where(groups == w)[0] for w in women}
    rows = []
    for col in scores.columns:
        s = -scores[col].values  # low VMHI -> puerperium
        base, boots = roc_auc_score(y_bin, s), []
        for _ in range(n_boot):
            ii = np.concatenate([idx_by_w[w] for w in rng.choice(women, len(women), replace=True)])
            if len(np.unique(y_bin[ii])) == 2:
                boots.append(roc_auc_score(y_bin[ii], s[ii]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"Index": col, "AUC (T4 vs pregnancy)": round(base, 3),
                     "95% CI (woman-level bootstrap)": f"{lo:.2f}–{hi:.2f}"})
    return pd.DataFrame(rows).set_index("Index")


# --------------------------------------------------------------------------- #
# Prediction helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Training models on the full dataset...")
def fit_full(X, y):
    lr = clone(get_models()["Logistic regression"]).fit(X.values, y)
    rf = clone(get_models()["Random Forest"]).fit(X.values, y)
    return {"Logistic regression": lr, "Random Forest": rf, "explainer": shap.TreeExplainer(rf)}


@st.cache_data(show_spinner="Training on all other women (leave-one-woman-out)...")
def predict_lowo(X, y, groups, idx):
    train = groups != groups[idx]
    lr = clone(get_models()["Logistic regression"]).fit(X.values[train], y[train])
    rf = clone(get_models()["Random Forest"]).fit(X.values[train], y[train])
    sv = shap_by_class(shap.TreeExplainer(rf).shap_values(X.iloc[[idx]]), len(CLASSES))[0]
    return {"Logistic regression": lr.predict_proba(X.values[[idx]])[0],
            "Random Forest": rf.predict_proba(X.values[[idx]])[0]}, sv


# --------------------------------------------------------------------------- #
# Sidebar: data source and options
# --------------------------------------------------------------------------- #
st.sidebar.title("🧬 Vaginal Metabolome XAI")
st.sidebar.caption("Explainable ML for gestational-stage metabolomics. "
                   "Research/educational demo, **not a diagnostic tool**.")

uploaded = st.sidebar.file_uploader("Data Sheet 1 (.xlsx)", type=["xlsx"],
                                    help="Public dataset from Severgnini et al., 2022.")
if uploaded is not None:
    file_bytes = uploaded.getvalue()
elif DEFAULT_FILE.exists():
    file_bytes = DEFAULT_FILE.read_bytes()
    st.sidebar.success(f"Using {DEFAULT_FILE.name}")
else:
    st.title("Vaginal metabolomic profiles during pregnancy and puerperium")
    st.info("Upload **Data Sheet 1.xlsx** (Severgnini et al., *Front Cell Infect Microbiol* 2022) "
            "in the sidebar, or place it next to `app.py`.")
    st.stop()

try:
    data, X_all, y, metabolites, ppm_map, n_misc = load_data(file_bytes)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the data: {e}")
    st.stop()

groups = data["woman"].values
drop_alc = st.sidebar.checkbox(
    "Exclude methanol, ethanol, isopropanol", value=False,
    help="Possible exogenous metabolites (swab handling, disinfectants). "
         "Reproduces the paper's sensitivity analysis.")
alc_found, _ = resolve(ALCOHOLS, metabolites)
features = [m for m in metabolites if not (drop_alc and m in alc_found)]
X = X_all[features]

core_pos, m1 = resolve(POS_CORE, metabolites)
core_neg, m2 = resolve(NEG_CORE, metabolites)
ext_pos, m3 = resolve(POS_EXT, metabolites)
ext_neg, m4 = resolve(NEG_EXT, metabolites)
vmhi_ok = not (m1 or m2 or m3 or m4)
sets = {"core": (core_pos, core_neg), "ext": (ext_pos, ext_neg)}

st.sidebar.markdown(f"**Model features:** {len(features)} metabolites  \n"
                    f"**Fixed seed:** {SEED}  \n"
                    f"**Validation:** woman-grouped {N_SPLITS}-fold CV")
st.sidebar.caption("Data: Severgnini et al., Front Cell Infect Microbiol 2022;12:838405.")

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
st.title("Explainable ML of vaginal metabolomic profiles: pregnancy and puerperium")
st.caption("Interactive companion to the paper. Gestational stage is known clinically, so the "
           "classifier is a vehicle for biomarker discovery and methodology, not a diagnostic.")

tab_data, tab_perf, tab_xai, tab_vmhi, tab_pred = st.tabs(
    ["📊 Data", "🎯 Model performance", "🔍 Explainability", "📈 VMHI", "🧪 Interactive prediction"])

# ---- Tab 1: Data ---------------------------------------------------------- #
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples used", len(data))
    c2.metric("Women", data["woman"].nunique())
    c3.metric("Metabolites", len(metabolites))
    c4.metric("Miscarriage rows excluded", n_misc)

    counts = data["time point"].value_counts().reindex(CLASSES)
    left, right = st.columns(2)
    with left:
        st.subheader("Samples per stage")
        st.bar_chart(counts)
        st.caption(f"Majority-class baseline accuracy: {counts.max() / counts.sum():.3f}")
    with right:
        st.subheader("PCA of log10 profiles")
        Z = StandardScaler().fit_transform(X)
        pca = PCA(n_components=2, random_state=SEED).fit(Z)
        P = pca.transform(Z)
        fig, ax = plt.subplots(figsize=(5.5, 4.4))
        for i, c in enumerate(CLASSES):
            ax.scatter(P[y == i, 0], P[y == i, 1], s=22, alpha=.7, label=c)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.legend(title="Stage")
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Preview data / metabolite name mapping"):
        st.dataframe(data.head(20), width="stretch")
        st.dataframe(pd.Series(ppm_map, name="clean_name").rename_axis("original_header"),
                     width="stretch")

# ---- Tab 2: Performance ---------------------------------------------------- #
with tab_perf:
    st.subheader("Woman-grouped repeated cross-validation")
    st.write("Women contribute 3–4 samples each, so folds are grouped by woman: no woman "
             "appears in both the training and test set of a fold.")
    c1, c2 = st.columns([1, 2])
    n_repeats = c1.slider("Repeats (paper uses 5)", 1, 5, 2)
    include_naive = c2.checkbox("Also run the naive-CV leakage check", value=True)
    if st.button("▶ Run evaluation", type="primary"):
        st.session_state["cv"] = run_cv(X, y, groups, n_repeats, include_naive)
        st.session_state["cv_key"] = (tuple(features), n_repeats)

    if "cv" in st.session_state and st.session_state.get("cv_key") == (tuple(features), n_repeats):
        cv = st.session_state["cv"]
        st.markdown("**Four-class stage prediction (T1/T2/T3/T4)**")
        t = pd.DataFrame({k: fmt(v) for k, v in cv["four"].items()}).T
        t.columns = ["Accuracy", "Balanced acc.", "Macro-F1", "AUC (OvR)"]
        st.dataframe(t, width="stretch")

        st.markdown("**Puerperium vs pregnancy (T4 vs T1–T3)**")
        tb = pd.DataFrame({k: fmt(v) for k, v in cv["binary"].items()}).T
        tb.columns = ["Accuracy", "Balanced acc.", "Macro-F1", "AUC"]
        st.dataframe(tb, width="stretch")
        st.caption("For T4 vs pregnancy, accuracy is uninformative (majority class ≈ 0.86); "
                   "use balanced accuracy and AUC.")

        non_base = [k for k in cv["four"] if k != "Majority baseline"]
        best = max(non_base, key=lambda k: cv["four"][k].macro_f1.mean())
        pred = cv["oof"][best].argmax(1)
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=CLASSES).plot(
            ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{best}: out-of-fold confusion matrix")
        l, r = st.columns([1, 1])
        l.pyplot(fig)
        plt.close(fig)
        if cv["leak"] is not None:
            r.markdown("**Naive vs grouped CV**")
            r.dataframe(cv["leak"], width="stretch")
            r.caption("If naive scores were clearly higher than grouped scores, ignoring the "
                      "repeated-measures structure would be inflating performance.")
    else:
        st.info("Click **Run evaluation** to compute the results for the current settings.")

# ---- Tab 3: Explainability --------------------------------------------------- #
with tab_xai:
    st.subheader("Which metabolites carry stage information?")
    st.warning("Methanol and ethanol can rank highly yet may be exogenous (swab handling, "
               "disinfectants). Use the sidebar toggle to see results without them.")
    shap_oof = oof_shap(X, y, groups)
    mean_abs = np.abs(shap_oof).mean(axis=0)
    shap_tbl = pd.DataFrame(mean_abs, index=features, columns=CLASSES)
    shap_tbl["overall"] = shap_tbl.mean(axis=1)
    shap_tbl = shap_tbl.sort_values("overall", ascending=False)

    top_n = st.slider("Number of metabolites to show", 5, 25, 15)
    l, r = st.columns(2)
    with l:
        st.markdown("**Mean |SHAP| (out-of-fold, Random Forest), stacked by stage**")
        top = shap_tbl.head(top_n).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 0.32 * top_n + 1.5))
        top[CLASSES].plot(kind="barh", stacked=True, colormap="viridis", ax=ax)
        ax.set_xlabel("mean |SHAP value|")
        st.pyplot(fig)
        plt.close(fig)
    with r:
        k_name = st.selectbox("Beeswarm for class", CLASSES, index=3,
                              format_func=lambda c: STAGE_NAMES[c])
        plt.figure()
        shap.summary_plot(shap_oof[:, :, CLASSES.index(k_name)], X, max_display=top_n, show=False)
        fig = plt.gcf()
        st.pyplot(fig)
        plt.close(fig)
    with st.expander("SHAP table"):
        st.dataframe(shap_tbl.round(4), width="stretch")

    st.divider()
    st.subheader("Paired contrast: third trimester vs puerperium")
    paired_tbl, n_pairs = paired_t3_t4(data, X_all, metabolites)
    n_sig = int((paired_tbl["q (BH-FDR)"] < 0.05).sum())
    st.write(f"Paired Wilcoxon signed-rank test in the **{n_pairs}** women with both samples, "
             f"Benjamini–Hochberg corrected. **{n_sig}** of {len(metabolites)} metabolites have "
             f"q < 0.05. Negative change = lower in puerperium (log10 scale).")
    st.dataframe(
        paired_tbl, width="stretch",
        column_config={
            "Median log10 change (T4 vs T3)": st.column_config.NumberColumn(format="%.3f"),
            "p": st.column_config.NumberColumn(format="%.2e"),
            "q (BH-FDR)": st.column_config.NumberColumn(format="%.2e"),
        })
    st.caption("With 30 pairs, the smallest possible exact two-sided Wilcoxon p-value is about "
               "1.9e-9, so very small values are expected for the strongest metabolites.")

# ---- Tab 4: VMHI ------------------------------------------------------------- #
with tab_vmhi:
    st.subheader("Vaginal Metabolomic Health Index (VMHI)")
    st.markdown(
        "Mean z-score of health-associated metabolites minus mean z-score of "
        "dysbiosis-associated metabolites (log10 scale). Defined a priori from published "
        "taxon–metabolite associations and **never fitted to stage labels**.\n\n"
        f"- **VMHI-core:** + {', '.join(POS_CORE)}; − {', '.join(NEG_CORE)}\n"
        f"- **VMHI-ext:** + {', '.join(POS_EXT)}; − {', '.join(NEG_EXT)}")
    if not vmhi_ok:
        st.error("Some VMHI metabolites are missing from this file: "
                 f"{m1 + m2 + m3 + m4}. VMHI is unavailable.")
    else:
        scores = vmhi_frame(X_all, sets)
        plot_df = scores.assign(Stage=data["time point"].values)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, col in zip(axes, ["VMHI_core", "VMHI_ext"]):
            sns.boxplot(data=plot_df, x="Stage", y=col, order=CLASSES, ax=ax,
                        showfliers=False, color="#cfe3f3")
            sns.stripplot(data=plot_df, x="Stage", y=col, order=CLASSES, ax=ax,
                          color="k", size=2.5, alpha=.5)
            ax.set_title(col)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("**Mean (SD) by stage**")
        summ = plot_df.groupby("Stage")[["VMHI_core", "VMHI_ext"]].agg(["mean", "std"]).round(3)
        st.dataframe(summ, width="stretch")

        y_bin = (y == 3).astype(int)
        st.markdown("**Discrimination of puerperium from pregnancy**")
        st.dataframe(vmhi_auc_table(scores, y_bin, groups), width="stretch")

        w3 = (data.assign(**scores)[data["time point"].isin(["T1", "T2", "T3"])]
              .pivot(index="woman", columns="time point", values=["VMHI_core", "VMHI_ext"]).dropna())
        for col in ["VMHI_core", "VMHI_ext"]:
            stat, p = stats.friedmanchisquare(w3[(col, "T1")], w3[(col, "T2")], w3[(col, "T3")])
            st.write(f"**{col}**: Friedman across T1–T3 (n = {len(w3)} women): "
                     f"χ² = {stat:.2f}, p = {p:.3f}")
        st.caption("Exploratory: two index variants evaluated without multiplicity correction. "
                   "Do not tune the metabolite sets to improve results.")

# ---- Tab 5: Interactive prediction ------------------------------------------- #
with tab_pred:
    st.subheader("Predict gestational stage and explain it")
    st.info("Research demo only. Gestational stage is known clinically; this tool illustrates "
            "how the model and its explanations behave, and is not for diagnosis.")
    mode = st.radio("Input", ["Pick a sample from the dataset (leave-one-woman-out)",
                              "Enter metabolite values manually"], horizontal=True)

    if mode.startswith("Pick"):
        labels = [f"{i}: {data.loc[i, 'sample']} (woman {data.loc[i, 'woman']}, "
                  f"true stage {data.loc[i, 'time point']})" for i in range(len(data))]
        idx = st.selectbox("Sample", range(len(data)), format_func=lambda i: labels[i])
        probs, sv = predict_lowo(X, y, groups, idx)
        x_full = X_all.iloc[idx]
        true_stage = data.loc[idx, "time point"]
        st.caption("Models were trained on all *other* women, so this sample's own woman never "
                   "appears in training.")
    else:
        avail_default = [m for m in resolve(DEFAULT_MANUAL, metabolites)[0] if m in features]
        chosen = st.multiselect("Metabolites to adjust (others fixed at the cohort median)",
                                features, default=avail_default)
        x_full = X_all.median().copy()
        cols = st.columns(3)
        for i, m in enumerate(chosen):
            lo, hi = float(X_all[m].min()), float(X_all[m].max())
            med = float(X_all[m].median())
            val = cols[i % 3].slider(f"{m} (log10)", lo, hi, med, step=0.01, key=f"s_{m}")
            x_full[m] = val
        full = fit_full(X, y)
        xr = pd.DataFrame([x_full[features].values], columns=features)
        probs = {n: full[n].predict_proba(xr.values)[0] for n in ["Logistic regression", "Random Forest"]}
        sv = shap_by_class(full["explainer"].shap_values(xr), len(CLASSES))[0]
        true_stage = None

    st.markdown("### Predicted stage probabilities")
    pc = pd.DataFrame(probs, index=[STAGE_NAMES[c] for c in CLASSES])
    l, r = st.columns([1, 1])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    pc.plot(kind="bar", ax=ax, width=0.8, color=["#1f77b4", "#9ecae1"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Predicted probability")
    ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.legend(title="Model", fontsize=8)
    l.pyplot(fig)
    plt.close(fig)
    best_model = "Logistic regression"
    pred_k = int(np.argmax(probs[best_model]))
    l.markdown(f"**Predicted stage (logistic regression):** {STAGE_NAMES[CLASSES[pred_k]]}"
               + (f"  \n**True stage:** {STAGE_NAMES[true_stage]}" if true_stage else ""))

    with r:
        st.markdown(f"**Why? Top SHAP contributions toward {CLASSES[pred_k]} (Random Forest)**")
        contrib = pd.Series(sv[:, pred_k], index=features)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).head(10).index).iloc[::-1]
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.barh(top.index, top.values, color=np.where(top.values >= 0, "#c0392b", "#2b6ca3"))
        ax.axvline(0, color="k", lw=.8)
        ax.set_xlabel("SHAP value (red pushes toward this stage, blue away)")
        st.pyplot(fig)
        plt.close(fig)

    if vmhi_ok:
        v = vmhi_single(x_full, X_all, sets)
        stage_means = vmhi_frame(X_all, sets).assign(Stage=data["time point"].values) \
            .groupby("Stage").mean().round(2)
        st.markdown("### VMHI for this profile")
        c1, c2 = st.columns(2)
        c1.metric("VMHI-core", f"{v['VMHI_core']:.2f}")
        c2.metric("VMHI-ext", f"{v['VMHI_ext']:.2f}")
        st.caption("Cohort mean VMHI by stage for comparison. Lower values mean less lactate/"
                   "branched-chain amino acids and more amines/short-chain fatty acids. "
                   "VMHI describes the metabolic profile; it is not a stage classifier, and "
                   "some early-pregnancy samples also have low values.")
        st.dataframe(stage_means.T, width="stretch")

st.divider()
st.caption("Single-cohort, proof-of-concept analysis of public data (one Italian centre; "
           "no external validation). Not for clinical use.")
