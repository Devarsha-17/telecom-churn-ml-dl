"""PAGE 2 - Dataset analysis. Reads artifacts produced by scripts/01_profile_dataset.py."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import EDA_DIR, PAPER_REFERENCE as REF

TABLES = ["columns", "describe_raw", "correlation", "missing_pattern", "tenure", "offnet_rules",
          "funnel", "paper_checks", "preview_head", "preview_random"]
STATUS_COLOR = {"match": "#d1fae5", "differs": "#fee2e2", "pending": "#fef3c7"}


@st.cache_data(show_spinner=False)
def load_artifacts(stamp: float):
    prof = json.loads((EDA_DIR / "profile.json").read_text())
    return prof, {t: pd.read_csv(EDA_DIR / f"{t}.csv") for t in TABLES}


def download(df, name, label="Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode(), file_name=f"{name}.csv",
                       mime="text/csv", key=f"dl_{name}")


st.title("📊 Dataset Analysis")
st.caption("Every number on this page is computed from the uploaded Expresso `Train.csv` "
           "(script `scripts/01_profile_dataset.py`). Paper values appear only as labelled references.")

pfile = EDA_DIR / "profile.json"
if not pfile.exists():
    st.error("Profile artifacts not found. Run `python scripts/01_profile_dataset.py` first.")
    st.stop()
prof, T = load_artifacts(pfile.stat().st_mtime)

fp = prof["fingerprint"]
with st.expander("Data provenance", expanded=False):
    st.write(f"**File:** `{fp.get('file_name')}` · **Size:** {fp.get('size_bytes', 0) / 1e6:,.1f} MB")
    st.write(f"**SHA-256:** `{fp.get('sha256')}`")
    st.write("The raw file is opened read-only. Cleaned data is a separate derived copy "
             "(`data/processed/`).")

# ---- metric cards -------------------------------------------------------------------------
n = prof["n_rows"]; ch = prof["churn_counts"]
c = st.columns(6)
c[0].metric("Rows", f"{n:,}")
c[1].metric("Columns", prof["n_columns"], help="Including user_id and the churn target")
c[2].metric("Predictors", len(prof["predictors_excl_id"]), help="Excluding user_id and churn")
c[3].metric("Churn rate", f"{prof['churn_rate'] * 100:.2f}%")
c[4].metric("Missing cells", f"{prof['total_missing_cells_raw']:,}")
c[5].metric("Rows with all usage cols missing", f"{prof['all_usage_missing_rows'] / n * 100:.1f}%")

tabs = st.tabs(["Preview", "Features & cleaning", "Missing values", "Duplicates", "Data types",
                "Churn distribution", "Statistics", "Correlation", "Paper vs. actual"])

# ---- Preview ------------------------------------------------------------------------------
with tabs[0]:
    which = st.radio("Rows to show", ["First 20 rows", "Random 20 rows (seed 42)"], horizontal=True)
    st.dataframe(T["preview_head"] if which.startswith("First") else T["preview_random"],
                 width="stretch", hide_index=True)
    st.caption(f"Preview of the raw file with original column names. Full file: {n:,} rows × {prof['n_columns']} columns.")

# ---- Features & cleaning ------------------------------------------------------------------
with tabs[1]:
    rep = prof["cleaning_report"]
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Column funnel")
        f = T["funnel"].copy()
        f["columns_plot"] = f["columns"].fillna(0)
        fig = go.Figure(go.Bar(y=f["stage"], x=f["columns_plot"], orientation="h",
                               text=[("pending" if pd.isna(v) else int(v)) for v in f["columns"]],
                               textposition="outside", marker_color="#2563eb"))
        fig.update_layout(height=330, margin=dict(l=0, r=30, t=10, b=0), yaxis=dict(autorange="reversed"),
                          xaxis_title="columns (features + target)")
        st.plotly_chart(fig, width="stretch")
        st.caption("17 predictors → 11 after cleaning → 10 after `off_net` → 9 selected by Boruta in the paper "
                   "(Boruta not yet run here).")
    with right:
        st.subheader("Cleaning operations applied")
        st.markdown(
            f"- Removed `user_id` (identifier): **{rep['id_column_removed']}**\n"
            f"- Paper columns removed: `{'`, `'.join(rep['dropped'])}`\n"
            f"- Paper columns not found in CSV: **{', '.join(rep['not_present']) or 'none'}**\n"
            f"- `tenure` ordinal-encoded with a fixed order (D 3-6 month = 0 … K > 24 month = 7); "
            f"no fitting, so no leakage\n"
            f"- Numeric columns stored as float32; the original CSV is untouched\n"
            f"- Imputation, scaling, Boruta and SMOTE are **not** done here: they are fitted on training folds only")
    st.subheader("Original feature list")
    col_tbl = T["columns"][["column", "role", "dtype", "n_unique", "missing_pct", "paper_action"]]
    st.dataframe(col_tbl, width="stretch", hide_index=True)
    a, b = st.columns(2)
    a.subheader("Cleaned feature list (11)")
    a.code(", ".join(rep["features_after_cleaning"]), language=None)
    b.subheader("After off_net (10)")
    eng = [x for x in rep["features_after_cleaning"] if x not in ("orange", "tigo")] + ["off_net"]
    b.code(", ".join(eng), language=None)
    st.info("`tenure` is kept as a candidate feature. The paper's nine Boruta-selected features exclude it, "
            "so Boruta is expected to reject `tenure`; this will be verified, not assumed.")
    st.subheader("How `off_net = tigo + orange` handles missing values")
    st.write("The paper gives the formula but not the missing-value rule, so it is made explicit. "
             "**Default: `impute_then_sum`**: tigo and orange are imputed separately inside each training "
             "fold, then summed in raw units (paper Fig. 1 imputes before feature engineering). "
             "The table shows the raw-space alternatives; all three give the same maximum (22161) as the paper.")
    st.dataframe(T["offnet_rules"], width="stretch", hide_index=True)
    st.caption("The paper's post-imputation mean/std (87.58 / 181.74) can only be compared after the "
               "imputation stage is implemented; that check is marked pending.")

# ---- Missing values -----------------------------------------------------------------------
with tabs[2]:
    cols = T["columns"].sort_values("missing_pct", ascending=False)
    fig = px.bar(cols, x="column", y="missing_pct", color="paper_action",
                 color_discrete_map={"dropped": "#ef4444", "kept": "#2563eb", "target": "#9ca3af"},
                 labels={"missing_pct": "% missing", "paper_action": "paper action"},
                 title="Missing values per column (raw data)")
    fig.update_layout(height=420, margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Missingness is structural, not random")
    mp = T["missing_pattern"]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=mp["n_usage_cols_missing"], y=mp["rows"], name="rows", marker_color="#93c5fd")
    fig.add_scatter(x=mp["n_usage_cols_missing"], y=mp["churn_rate"] * 100, name="churn rate %",
                    mode="lines+markers", marker_color="#dc2626", secondary_y=True)
    fig.update_xaxes(title="number of the 9 usage columns that are missing in a row")
    fig.update_yaxes(title_text="rows", secondary_y=False)
    fig.update_yaxes(title_text="churn rate (%)", secondary_y=True)
    fig.update_layout(height=380, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    allna = mp[mp["n_usage_cols_missing"] == 9].iloc[0]; none = mp[mp["n_usage_cols_missing"] == 0].iloc[0]
    st.warning(f"{int(allna['rows']):,} rows ({allna['pct_of_rows']:.1f}%) have **all** nine usage columns missing "
               f"and a churn rate of {allna['churn_rate'] * 100:.1f}%, versus {none['churn_rate'] * 100:.1f}% for "
               f"fully observed rows. Missing usage is therefore strongly linked to churn. This is why imputation "
               f"must be fitted on training folds only and is worth examining when interpreting the models.")
    download(cols, "missing_values")

# ---- Duplicates ---------------------------------------------------------------------------
with tabs[3]:
    d = prof["duplicates"]
    c = st.columns(4)
    c[0].metric("Exact duplicate rows", f"{d['exact_duplicate_rows_all_columns']:,}")
    c[1].metric("Duplicate user_id", f"{d['duplicate_user_ids']:,}")
    c[2].metric("Duplicates without user_id", f"{d['duplicate_rows_excluding_user_id']:,}")
    c[3].metric("Extra copies after paper cleaning", f"{d['duplicate_rows_after_paper_cleaning_extra_copies']:,}")
    st.write(f"After cleaning, {d['rows_in_duplicate_groups_after_cleaning']:,} rows fall into "
             f"{d['duplicate_groups_after_cleaning']:,} groups of identical feature vectors; "
             f"{d['duplicate_rows_that_are_all_usage_missing']:,} of them are all-missing rows. "
             f"**{d['duplicate_groups_with_conflicting_labels']:,} groups contain both churn and no-churn customers**, "
             f"which caps achievable accuracy on those rows.")
    st.info(d["note"])

# ---- Data types ---------------------------------------------------------------------------
with tabs[4]:
    st.dataframe(T["columns"][["column", "dtype", "non_null", "missing", "n_unique", "role"]],
                 width="stretch", hide_index=True)
    st.caption("Categorical columns (region, tenure, mrg, top_pack) are stored as pandas `category`; "
               "only tenure is used as a model feature (ordinal-encoded).")
    download(T["columns"], "column_summary")

# ---- Churn distribution -------------------------------------------------------------------
with tabs[5]:
    a, b = st.columns(2)
    fig = px.pie(names=["No churn", "Churn"], values=[ch["no_churn"], ch["churn"]],
                 color_discrete_sequence=["#60a5fa", "#fb923c"], hole=0.45, title="Class distribution")
    a.plotly_chart(fig, width="stretch")
    t = T["tenure"]
    fig = px.bar(t, x="tenure_label", y="churn_rate", text=t["churn_rate"].map(lambda v: f"{v:.1%}"),
                 title="Churn rate by tenure band", labels={"tenure_label": "tenure", "churn_rate": "churn rate"})
    fig.update_layout(xaxis_tickangle=-30)
    b.plotly_chart(fig, width="stretch")
    st.write(f"No churn: **{ch['no_churn']:,}** · Churn: **{ch['churn']:,}** "
             f"(imbalance {ch['no_churn'] / ch['churn']:.2f} : 1). "
             f"{t.loc[t['tenure'] == t['tenure'].max(), 'rows'].iloc[0] / n:.1%} of customers are in the "
             f"`K > 24 month` band, so tenure carries little spread.")
    sc = prof["split_check"]
    st.subheader("Stratified 60:40 split (paper protocol)")
    st.dataframe(pd.DataFrame({
        "": ["train rows", "test rows", "train churn", "test churn"],
        "our split (stratify=y, seed 42)": [sc["train_rows"], sc["test_rows"], sc["train_churn"], sc["test_churn"]],
        "paper (Fig. 3)": [REF["train_rows"], REF["test_rows"], REF["train_churn"]["churn"], REF["test_churn"]["churn"]],
    }), width="stretch", hide_index=True)
    st.success("Identical to the paper's reported counts" if sc["matches_paper"] else "Differs from the paper")

# ---- Statistics ---------------------------------------------------------------------------
with tabs[6]:
    st.write("Statistics of the **raw** numeric columns, computed on observed (non-missing) values only. "
             "The paper's Table 3 is computed after imputation, so means differ by design.")
    st.dataframe(T["describe_raw"], width="stretch", hide_index=True)
    download(T["describe_raw"], "statistical_summary")

# ---- Correlation --------------------------------------------------------------------------
with tabs[7]:
    corr = T["correlation"].set_index("feature")
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                    title="Pearson correlation (pairwise-complete, raw data, off_net = tigo+orange)")
    fig.update_layout(height=620)
    st.plotly_chart(fig, width="stretch")
    cc = corr["churn"].drop("churn").sort_values(key=abs, ascending=False)
    st.plotly_chart(px.bar(cc, orientation="h", labels={"value": "correlation with churn", "feature": ""},
                           title="Correlation with churn").update_layout(showlegend=False, height=380,
                           yaxis=dict(autorange="reversed")), width="stretch")
    st.caption("`orange`/`tigo` are shown for the 11-feature stage; `off_net` is computed with the "
               "min_count=1 rule on raw data purely for display. Linear correlation understates the "
               "non-linear structure that tree models exploit.")
    download(T["correlation"], "correlation_matrix")

# ---- Paper vs actual ----------------------------------------------------------------------
with tabs[8]:
    pc = T["paper_checks"]
    c = st.columns(3)
    for col, s in zip(c, ["match", "differs", "pending"]):
        col.metric(s.capitalize(), int((pc["status"] == s).sum()))
    styled = pc.style.apply(lambda r: [f"background-color: {STATUS_COLOR[r['status']]}; color: #111"
                                       if k == "status" else "" for k in r.index], axis=1)
    st.dataframe(styled, width="stretch", hide_index=True)
    diff = pc[pc["status"] == "differs"]
    for _, r in diff.iterrows():
        st.warning(f"**{r['check']}**: paper {r['paper']} vs CSV {r['actual']}. {r['note']}")
    st.caption("Paper values are references transcribed from the paper, not our results. "
               "'pending' means the pipeline stage needed for the check is not implemented yet.")
    download(pc, "paper_vs_actual_checks")
