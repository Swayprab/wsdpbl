import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

st.set_page_config(
    page_title="Walmart CA_1 | Replenishment & Work Systems",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean, minimalist styling — adapts cleanly to Streamlit dark & light themes
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.5rem;
        max-width: 1440px;
    }
    h1 {
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        margin-bottom: 0.15rem !important;
    }
    h2, h3 {
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        margin-top: 0.25rem !important;
        margin-bottom: 0.5rem !important;
    }
    [data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 12px 16px;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.75;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.65rem !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 0.9rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 0.2rem;
        font-size: 0.92rem;
        font-weight: 500;
    }
    div[data-testid="stExpander"] {
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
    }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# SIDEBAR (COLLAPSED BY DEFAULT FOR CLEAN VIEW)
# ---------------------------------------------------------
st.sidebar.header("Configuration")
uploaded = st.sidebar.file_uploader(
    "Upload POS Dataset (CSV / XLSX)",
    type=["csv", "xlsx"],
    help="Defaults to walmart_pos_transactions-v3.csv",
)

st.sidebar.subheader("Inventory Policy (s, S)")
csl_map = {"90% (z=1.28)": 1.28, "95% (z=1.65)": 1.65, "98% (z=2.05)": 2.05, "99% (z=2.33)": 2.33}
csl_label = st.sidebar.selectbox("Cycle Service Level", list(csl_map.keys()), index=1)
z_score = csl_map[csl_label]
lead_time_mult = st.sidebar.slider("Lead Time Multiplier", 0.5, 2.0, 1.0, 0.25)
ordering_cost = st.sidebar.number_input("Ordering Cost K ($)", 10.0, 200.0, 50.0, 10.0)
holding_rate = st.sidebar.slider("Holding Rate (h)", 0.10, 0.40, 0.25, 0.05)

st.sidebar.subheader("ER03 Ergonomic Weights")
pen_golden = st.sidebar.number_input("Golden Zone (75–130 cm)", 1, 5, 1)
pen_overhead = st.sidebar.number_input("Overhead (>130 cm)", 1, 10, 3)
pen_floor = st.sidebar.number_input("Floor (<75 cm)", 1, 10, 5)
max_skus = st.sidebar.slider("SKUs to Model", 30, 150, 150, 10)

@st.cache_data(show_spinner="Loading POS dataset...")
def load_raw_data(file_obj):
    if file_obj is None:
        for cand in ["walmart_pos_transactions-v3.csv", "walmart_pos_transactions-v2.csv", "walmart_pos_transactions.csv"]:
            if os.path.exists(cand):
                return pd.read_csv(cand), cand
        return None, None
    if file_obj.name.lower().endswith(".xlsx"):
        return pd.read_excel(file_obj), file_obj.name
    return pd.read_csv(file_obj, encoding="latin1"), file_obj.name

raw_df, dataset_name = load_raw_data(uploaded)
if raw_df is None:
    st.error("Place `walmart_pos_transactions-v3.csv` in the same folder as `app-v4.py` or upload a dataset via the sidebar.")
    st.stop()

@st.cache_data(show_spinner="Training K-Means, Demand Forecaster & Affinity Engine...")
def run_ml_pipeline(df_in, max_n):
    col_rename = {
        "Invoice": "InvoiceNo", "Transaction_ID": "InvoiceNo", "Basket_InvoiceNo": "InvoiceNo",
        "Price": "UnitPrice", "Item_ID": "StockCode", "SKU_ID": "StockCode",
        "Product_Description": "Description", "Quantity_Sold": "Quantity",
        "Timestamp": "InvoiceDate", "Date": "InvoiceDate",
    }
    df = df_in.rename(columns={k: v for k, v in col_rename.items() if k in df_in.columns}).copy()
    if "Description" not in df.columns:
        df["Description"] = df["StockCode"].astype(str)
    if "UnitPrice" not in df.columns:
        df["UnitPrice"] = 4.99
    if "Category" not in df.columns:
        df["Category"] = "FOODS"

    raw_count = len(df)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df_clean = df[(~df["InvoiceNo"].str.startswith("C")) & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    df_clean["Date"] = pd.to_datetime(df_clean["InvoiceDate"], errors="coerce").dt.date
    df_clean = df_clean.dropna(subset=["Date", "StockCode"])
    df_clean["Revenue"] = df_clean["Quantity"] * df_clean["UnitPrice"]
    removed_count = raw_count - len(df_clean)

    top_codes = df_clean.groupby("StockCode")["Quantity"].sum().nlargest(max_n).index
    df_model = df_clean[df_clean["StockCode"].isin(top_codes)].copy()

    all_dates = pd.date_range(df_model["Date"].min(), df_model["Date"].max(), freq="D").date
    n_days = max(1, len(all_dates))

    daily_agg = df_model.groupby(["Date", "StockCode"], as_index=False).agg(Quantity_Sold=("Quantity", "sum"), Revenue=("Revenue", "sum"))
    full_grid = pd.MultiIndex.from_product([all_dates, top_codes], names=["Date", "StockCode"]).to_frame(index=False)
    full_daily = full_grid.merge(daily_agg, on=["Date", "StockCode"], how="left").fillna(0)

    sku_info = df_model.groupby("StockCode", as_index=False).agg(
        Description=("Description", "first"), Category=("Category", "first"), UnitPrice=("UnitPrice", "median")
    )
    full_daily = full_daily.merge(sku_info[["StockCode", "Category", "UnitPrice"]], on="StockCode", how="left")
    full_daily = full_daily.sort_values(["StockCode", "Date"]).reset_index(drop=True)

    sku_stats = (
        full_daily.groupby("StockCode", as_index=False)
        .agg(
            Total_Qty=("Quantity_Sold", "sum"),
            Annual_Revenue=("Revenue", "sum"),
            Order_Frequency_Days=("Quantity_Sold", lambda x: int((x > 0).sum())),
            Avg_Daily_Demand=("Quantity_Sold", "mean"),
            Daily_StdDev=("Quantity_Sold", "std"),
        )
    )
    master = sku_info.merge(sku_stats, on="StockCode")

    # Model 1: K-Means + Elbow
    X_cl = StandardScaler().fit_transform(master[["Total_Qty", "Order_Frequency_Days", "Daily_StdDev"]])
    elbow = []
    for k in range(2, 7):
        km_k = KMeans(n_clusters=k, random_state=42, n_init="auto")
        lb = km_k.fit_predict(X_cl)
        elbow.append({"k": k, "Inertia": round(float(km_k.inertia_), 2), "Silhouette": round(float(silhouette_score(X_cl, lb)), 4)})
    elbow_df = pd.DataFrame(elbow)

    km3 = KMeans(n_clusters=3, random_state=42, n_init="auto")
    master["_c"] = km3.fit_predict(X_cl)
    sil_score = float(silhouette_score(X_cl, master["_c"]))
    order = master.groupby("_c")["Total_Qty"].mean().sort_values(ascending=False).index.tolist()
    lmap = {order[0]: "Class A", order[1]: "Class B", order[2]: "Class C"}
    master["AI_Cluster"] = master["_c"].map(lmap)
    master.drop(columns=["_c"], inplace=True)

    # Model 2: Supervised Demand Forecasting (80/20 Temporal Holdout)
    fd = full_daily.copy()
    fd["Date_dt"] = pd.to_datetime(fd["Date"])
    fd["dow"] = fd["Date_dt"].dt.dayofweek
    fd["month"] = fd["Date_dt"].dt.month
    fd["day_of_month"] = fd["Date_dt"].dt.day
    fd["is_weekend"] = (fd["dow"] >= 5).astype(int)
    fd["is_payday"] = fd["day_of_month"].isin([1, 2, 15, 16]).astype(int)
    fd["is_holiday_season"] = fd["month"].isin([11, 12]).astype(int)
    fd["cat_code"] = fd["Category"].map({"FOODS": 0, "HOUSEHOLD": 1, "HOBBIES": 2}).fillna(0)

    g = fd.groupby("StockCode")["Quantity_Sold"]
    fd["lag_1"] = g.shift(1)
    fd["lag_7"] = g.shift(7)
    fd["lag_14"] = g.shift(14)
    fd["roll_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    fd["roll_mean_14"] = g.transform(lambda s: s.shift(1).rolling(14).mean())
    fd["roll_mean_28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
    fd["roll_std_14"] = g.transform(lambda s: s.shift(1).rolling(14).std())

    fd_ml = fd.dropna().copy()
    cutoff = fd_ml["Date_dt"].max() - pd.Timedelta(days=max(14, int(n_days * 0.20) - 1))
    train_df = fd_ml[fd_ml["Date_dt"] < cutoff].copy()
    test_df = fd_ml[fd_ml["Date_dt"] >= cutoff].copy()

    feat_cols = [
        "dow", "month", "is_weekend", "is_payday", "is_holiday_season", "cat_code", "UnitPrice",
        "lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_mean_14", "roll_mean_28", "roll_std_14"
    ]
    X_tr, y_tr = train_df[feat_cols], train_df["Quantity_Sold"]
    X_te, y_te = test_df[feat_cols], test_df["Quantity_Sold"]

    ridge = Ridge(alpha=10.0).fit(X_tr, y_tr)
    rf = RandomForestRegressor(n_estimators=55, max_depth=10, min_samples_leaf=8, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    hgb = HistGradientBoostingRegressor(max_iter=130, max_depth=6, learning_rate=0.05, min_samples_leaf=20, random_state=42).fit(X_tr, y_tr)

    pred_dict = {
        "Baseline (7-Day MA)": test_df["roll_mean_7"].values,
        "Ridge Regression": np.clip(ridge.predict(X_te), 0, None),
        "Random Forest": np.clip(rf.predict(X_te), 0, None),
        "HistGradientBoosting": np.clip(hgb.predict(X_te), 0, None),
    }
    bench_df = pd.DataFrame([
        {
            "Model": nm,
            "MAE": round(mean_absolute_error(y_te, yh), 3),
            "RMSE": round(root_mean_squared_error(y_te, yh), 3),
            "R²": round(r2_score(y_te, yh), 4),
            "WAPE %": round((np.abs(y_te - yh).sum() / max(1, y_te.sum())) * 100, 2),
        }
        for nm, yh in pred_dict.items()
    ])
    test_df["ML_Pred"] = pred_dict["HistGradientBoosting"]
    fi_df = pd.DataFrame({"Feature": feat_cols, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False).reset_index(drop=True)

    last_30 = test_df["Date_dt"].max() - pd.Timedelta(days=29)
    sku_fc = test_df[test_df["Date_dt"] >= last_30].groupby("StockCode", as_index=False).agg(ML_Pred_Daily=("ML_Pred", "mean"))
    master = master.merge(sku_fc, on="StockCode", how="left")
    master["ML_Pred_Daily"] = master["ML_Pred_Daily"].fillna(master["Avg_Daily_Demand"])

    daily_holdout = test_df.groupby("Date", as_index=False).agg(
        Actual=("Quantity_Sold", "sum"), ML_Forecast=("ML_Pred", "sum"), Baseline_MA7=("roll_mean_7", "sum")
    )
    sku_test_series = test_df[["Date", "StockCode", "Quantity_Sold", "ML_Pred"]].copy()

    # Model 3: Market Basket Correlation & Proximity
    basket_mat = df_model.assign(present=1).pivot_table(index="InvoiceNo", columns="StockCode", values="present", aggfunc="max", fill_value=0)
    n_baskets = len(basket_mat)
    corr_mat = basket_mat.corr().fillna(0)
    co_occur = basket_mat.T.dot(basket_mat)
    item_counts = basket_mat.sum(axis=0)
    desc_map = dict(zip(master["StockCode"], master["Description"]))
    opt_zone_map = {"Class A": "Golden Zone", "Class B": "Overhead", "Class C": "Floor"}
    zone_sku_map = {r["StockCode"]: opt_zone_map[r["AI_Cluster"]] for _, r in master.iterrows()}

    min_co = max(10, int(n_baskets * 0.003))
    pair_rows = []
    for a in basket_mat.columns:
        if item_counts[a] < min_co:
            continue
        for b in basket_mat.columns:
            if a == b:
                continue
            ab = int(co_occur.loc[a, b])
            if ab < min_co:
                continue
            conf = ab / item_counts[a]
            lift = conf / (item_counts[b] / n_baskets)
            r_val = float(corr_mat.loc[a, b])
            action = (
                f"Adjacent Bay ({zone_sku_map[a]})"
                if (lift >= 2.2 and conf >= 0.42)
                else (f"Same Aisle ({zone_sku_map[a]})" if lift >= 1.5 else "Endcap Pair")
            )
            pair_rows.append({
                "Anchor_SKU": a, "Anchor_Item": desc_map[a],
                "Companion_SKU": b, "Companion_Item": desc_map[b],
                "Baskets": ab, "Support %": round(ab / n_baskets * 100, 1),
                "Confidence %": round(conf * 100, 1), "Lift": round(lift, 2),
                "Correlation r": round(r_val, 3), "Proximity Rule": action,
            })
    pairs_df = pd.DataFrame(pair_rows)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(["Correlation r", "Lift"], ascending=False).reset_index(drop=True)

    return {
        "master": master, "elbow_df": elbow_df, "sil_score": sil_score,
        "bench_df": bench_df, "fi_df": fi_df, "daily_holdout": daily_holdout,
        "sku_test_series": sku_test_series, "corr_mat": corr_mat, "pairs_df": pairs_df,
        "n_days": n_days, "n_baskets": n_baskets, "clean_rows": len(df_clean),
        "removed_count": removed_count, "train_n": len(train_df), "test_n": len(test_df),
    }

def clean_fig(fig, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=38, b=10),
        font=dict(size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.16)", zeroline=False)
    return fig

res = run_ml_pipeline(raw_df, max_skus)
master = res["master"].copy()
elbow_df = res["elbow_df"]
bench_df = res["bench_df"]
fi_df = res["fi_df"]
daily_holdout = res["daily_holdout"]
sku_test_series = res["sku_test_series"]
corr_mat = res["corr_mat"]
pairs_df = res["pairs_df"]
desc_map = dict(zip(master["StockCode"], master["Description"]))

# Live Inventory & Ergonomic Math
rng = np.random.default_rng(2026)
base_lt = np.where(master["AI_Cluster"] == "Class A", 2, np.where(master["AI_Cluster"] == "Class B", 3, 5))
master["Lead_Time"] = np.maximum(1, np.round(base_lt * lead_time_mult)).astype(int)
master["Safety_Stock"] = np.ceil(z_score * master["Daily_StdDev"] * np.sqrt(master["Lead_Time"])).astype(int)
master["Static_s"] = np.ceil(master["Avg_Daily_Demand"] * master["Lead_Time"] + master["Safety_Stock"]).astype(int)
master["ML_Dynamic_s"] = np.ceil(master["ML_Pred_Daily"] * master["Lead_Time"] + master["Safety_Stock"]).astype(int)
master["EOQ"] = np.ceil(np.sqrt((2.0 * (master["Avg_Daily_Demand"] * 365.0) * ordering_cost) / (holding_rate * master["UnitPrice"]))).astype(int)
master["Order_Up_To_S"] = master["ML_Dynamic_s"] + master["EOQ"]
master = master.sort_values("Total_Qty", ascending=False).reset_index(drop=True)

on_hand = []
for idx, row in master.iterrows():
    if idx % 4 == 0:
        on_hand.append(max(0, int(row["ML_Dynamic_s"] * rng.uniform(0.45, 0.90))))
    else:
        on_hand.append(int(rng.uniform(row["ML_Dynamic_s"] + 8, row["Order_Up_To_S"])))
master["On_Hand"] = on_hand
master["Status"] = np.where(master["On_Hand"] <= master["ML_Dynamic_s"], "REORDER", "OK")
master["Order_Qty"] = np.where(master["Status"] == "REORDER", master["Order_Up_To_S"] - master["On_Hand"], 0)

# Balanced Baseline Random Slotting vs AI Golden-Zone Slotting
zones_pool = (["Floor"] * (len(master) // 3)) + (["Overhead"] * (len(master) // 3)) + (["Golden Zone"] * (len(master) - 2 * (len(master) // 3)))
rng.shuffle(zones_pool)
master["Baseline_Zone"] = zones_pool
opt_map = {"Class A": "Golden Zone", "Class B": "Overhead", "Class C": "Floor"}
master["AI_Zone"] = master["AI_Cluster"].map(opt_map)

pen_map = {"Golden Zone": pen_golden, "Overhead": pen_overhead, "Floor": pen_floor}
master["Baseline_Ergo"] = master["Avg_Daily_Demand"] * master["Baseline_Zone"].map(pen_map)
master["Optimized_Ergo"] = master["Avg_Daily_Demand"] * master["AI_Zone"].map(pen_map)

# Key Headline Numbers
fpc_data = pd.DataFrame([
    (1, "Walk aisle with clipboard to inspect shelves", "Transport", 110, "Eliminated", 0),
    (2, "Manually count remaining units in shelf facings", "Inspection", 95, "Eliminated", 0),
    (3, "Check static reorder sheet for threshold", "Inspection", 60, "Operation", 10),
    (4, "Wait for department lead sign-off", "Delay", 180, "Eliminated", 0),
    (5, "Walk to backroom bins for replenishment cart", "Transport", 75, "Transport", 65),
    (6, "Search unorganized rack for SKU", "Delay", 85, "Eliminated", 0),
    (7, "Push cart to sales floor (Co-located bays)", "Transport", 65, "Transport", 48),
    (8, "Restock SKU onto Golden-Zone shelf", "Operation", 70, "Operation", 42),
    (9, "Update manual restock logbook", "Storage", 40, "Operation", 8),
], columns=["Step", "Activity", "Current", "Manual (s)", "Proposed", "AI (s)"])

tot_curr = int(fpc_data["Manual (s)"].sum())
tot_prop = int(fpc_data["AI (s)"].sum())
time_cut_pct = (tot_curr - tot_prop) / tot_curr * 100

total_base_ergo = master["Baseline_Ergo"].sum()
total_opt_ergo = master["Optimized_Ergo"].sum()
ergo_cut_pct = (total_base_ergo - total_opt_ergo) / total_base_ergo * 100

alert_count = int((master["Status"] == "REORDER").sum())
store_r2 = r2_score(daily_holdout["Actual"], daily_holdout["ML_Forecast"])
store_mape = (np.abs(daily_holdout["Actual"] - daily_holdout["ML_Forecast"]) / daily_holdout["Actual"]).mean() * 100

# ---------------------------------------------------------
# COMPACT HEADER + 4 FOCUSED KPI CARDS
# ---------------------------------------------------------
h_left, h_right = st.columns([3, 1])
with h_left:
    st.title("Walmart CA_1 — Replenishment & Work Systems")
    st.caption(
        f"IM233AI PBL  ·  {res['clean_rows']:,} POS transactions ({res['n_baskets']:,} baskets)  ·  "
        f"{len(master)} SKUs  ·  ${master['Annual_Revenue'].sum():,.0f} annual sales"
    )
with h_right:
    st.markdown(
        "<div style='text-align:right; padding-top:0.6rem; opacity:0.65; font-size:0.82rem;'>"
        "Use sidebar (top-left) to tune parameters</div>",
        unsafe_allow_html=True,
    )

k1, k2, k3, k4 = st.columns(4)
k1.metric("Cycle Time Saved (MS01)", f"{time_cut_pct:.1f}%", f"{tot_curr}s → {tot_prop}s  (−{tot_curr - tot_prop}s)", delta_color="normal")
k2.metric("Ergonomic Strain Cut (ER03)", f"{ergo_cut_pct:.1f}%", f"{total_base_ergo:,.0f} → {total_opt_ergo:,.0f} pts/day", delta_color="normal")
k3.metric("ML Forecast Accuracy", f"R² {store_r2:.3f}", f"{store_mape:.1f}% daily MAPE  ·  Sil {res['sil_score']:.2f}", delta_color="normal")
k4.metric("Active Reorder Alerts", f"{alert_count} / {len(master)}", "SKUs at or below s_ML", delta_color="off")

# ---------------------------------------------------------
# 4 CLEAN TABS (MOST IMPORTANT FIRST)
# ---------------------------------------------------------
tab_ws, tab_inv, tab_prox, tab_ml = st.tabs([
    "Work Study & Ergonomics",
    "Inventory Control (s, S)",
    "Shelf Proximity",
    "AI Models & Validation",
])

# =========================================================
# TAB 1: WORK STUDY (MS01) & ERGONOMICS (ER03) — ABOVE THE FOLD
# =========================================================
with tab_ws:
    col_l, col_r = st.columns([1.25, 1], gap="large")

    with col_l:
        st.subheader("MS01 Flow Process Chart — Manual vs. AI-Assisted")
        fig_fpc = px.bar(
            fpc_data.melt(id_vars=["Step", "Activity"], value_vars=["Manual (s)", "AI (s)"], var_name="Workflow", value_name="Seconds"),
            x="Step", y="Seconds", color="Workflow", barmode="group", hover_name="Activity",
            color_discrete_map={"Manual (s)": "#E07A5F", "AI (s)": "#2ECC71"},
        )
        fig_fpc.update_xaxes(dtick=1, title="Process Step")
        fig_fpc.update_yaxes(title="Seconds")
        st.plotly_chart(clean_fig(fig_fpc, height=300), use_container_width=True)

        st.dataframe(
            fpc_data,
            use_container_width=True,
            hide_index=True,
            height=265,
            column_config={
                "Step": st.column_config.NumberColumn(width="small"),
                "Manual (s)": st.column_config.NumberColumn(format="%d s", width="small"),
                "AI (s)": st.column_config.NumberColumn(format="%d s", width="small"),
            },
        )

    with col_r:
        st.subheader("ER03 Anthropometric Golden-Zone Slotting")
        comp_df = master.groupby("AI_Cluster", as_index=False).agg(Baseline=("Baseline_Ergo", "sum"), AI_Slotted=("Optimized_Ergo", "sum"))
        fig_ergo = px.bar(
            comp_df.melt(id_vars="AI_Cluster", var_name="Layout", value_name="Daily Cost"),
            x="AI_Cluster", y="Daily Cost", color="Layout", barmode="group",
            color_discrete_map={"Baseline": "#E07A5F", "AI_Slotted": "#4F8BF9"},
        )
        fig_ergo.update_xaxes(title=None)
        fig_ergo.update_yaxes(title="Daily Ergonomic Penalty")
        st.plotly_chart(clean_fig(fig_ergo, height=300), use_container_width=True)

        # Clean compact rack planogram table
        rack_df = pd.DataFrame([
            ("Overhead (>130 cm)", f"Penalty = {pen_overhead}", "Class B (Medium)", int((master["AI_Cluster"] == "Class B").sum())),
            ("Golden Zone (75–130 cm)", f"Penalty = {pen_golden}", "Class A (High Velocity)", int((master["AI_Cluster"] == "Class A").sum())),
            ("Floor (<75 cm)", f"Penalty = {pen_floor}", "Class C (Low Velocity)", int((master["AI_Cluster"] == "Class C").sum())),
        ], columns=["Shelf Tier", "Strain Weight", "Assigned Cluster", "SKUs"])
        st.dataframe(rack_df, use_container_width=True, hide_index=True)

        with st.expander("Live Tabletop Rack Violation Checker (Exhibition Demo)", expanded=False):
            d_sku = st.selectbox("Select Box on Physical Rack", master["StockCode"] + " — " + master["Description"])
            d_row = master[master["StockCode"] == d_sku.split(" — ")[0]].iloc[0]
            placed = st.radio("Shelf Placement", ["Overhead", "Golden Zone", "Floor"], index=2, horizontal=True)
            p_now, ideal_z = pen_map[placed], d_row["AI_Zone"]
            p_opt = pen_map[ideal_z]
            c_now, c_opt = d_row["Avg_Daily_Demand"] * p_now, d_row["Avg_Daily_Demand"] * p_opt
            if placed == ideal_z:
                st.success(f"Optimal — {d_row['AI_Cluster']} item is in {ideal_z} (Penalty {p_now}, {c_now:.1f} pts/day).")
            else:
                st.error(f"Violation — {d_row['AI_Cluster']} in {placed} (P={p_now}). Move to {ideal_z} (P={p_opt}) to cut strain {c_now:.1f} → {c_opt:.1f} pts/day.")

# =========================================================
# TAB 2: DYNAMIC (s, S) INVENTORY CONTROL
# =========================================================
with tab_inv:
    top_l, top_r = st.columns([1.35, 1], gap="large")

    with top_l:
        f_col1, f_col2 = st.columns([1.2, 1])
        with f_col1:
            st.subheader("Live Reorder Queue")
        with f_col2:
            only_alerts = st.toggle("Show REORDER alerts only", value=True)

        cols_s = ["StockCode", "Description", "AI_Cluster", "Lead_Time", "ML_Dynamic_s", "Order_Up_To_S", "On_Hand", "Status", "Order_Qty"]
        tbl = master[cols_s].copy()
        if only_alerts:
            tbl = tbl[tbl["Status"] == "REORDER"]

        def hi_stat(val):
            if val == "REORDER":
                return "background-color: rgba(231,76,60,0.22); color: #ff6b6b; font-weight: 600;"
            if val == "OK":
                return "background-color: rgba(46,204,113,0.18); color: #2ecc71; font-weight: 600;"
            return ""

        st.dataframe(tbl.style.map(hi_stat, subset=["Status"]), use_container_width=True, hide_index=True, height=440)

    with top_r:
        st.subheader("30-Day (s, S) Trajectory Simulator")
        sel_sim = st.selectbox("Inspect SKU", master["StockCode"] + " — " + master["Description"], label_visibility="collapsed")
        rs = master[master["StockCode"] == sel_sim.split(" — ")[0]].iloc[0]

        s_rng = np.random.default_rng(101)
        inv, s_pt, S_pt, ss_pt, lt_d = int(rs["Order_Up_To_S"]), int(rs["ML_Dynamic_s"]), int(rs["Order_Up_To_S"]), int(rs["Safety_Stock"]), int(rs["Lead_Time"])
        pending, dx, iy, trigs, in_flight = {}, [], [], [], False
        for day in range(1, 31):
            if day in pending:
                inv += pending.pop(day)
                in_flight = False
            dem = max(0, int(round(s_rng.normal(rs["ML_Pred_Daily"], rs["Daily_StdDev"]))))
            inv = max(0, inv - dem)
            dx.append(day)
            iy.append(inv)
            if inv <= s_pt and not in_flight:
                pending[day + lt_d] = S_pt - inv
                in_flight = True
                trigs.append((day, inv))

        fig_sim = go.Figure()
        fig_sim.add_trace(go.Scatter(x=dx, y=iy, mode="lines+markers", name="On-Hand I(t)", line=dict(color="#4F8BF9", width=2.5)))
        fig_sim.add_hline(y=S_pt, line_dash="dash", line_color="#2ECC71", annotation_text=f"S = {S_pt}")
        fig_sim.add_hline(y=s_pt, line_dash="dash", line_color="#E74C3C", annotation_text=f"s_ML = {s_pt}")
        fig_sim.add_hline(y=ss_pt, line_dash="dot", line_color="#F39C12", annotation_text=f"SS = {ss_pt}")
        if trigs:
            fig_sim.add_trace(go.Scatter(x=[t[0] for t in trigs], y=[t[1] for t in trigs], mode="markers", name="Reorder Trigger", marker=dict(color="#E74C3C", size=10, symbol="diamond")))
        fig_sim.update_xaxes(title="Day")
        fig_sim.update_yaxes(title="Units")
        st.plotly_chart(clean_fig(fig_sim, height=340), use_container_width=True)
        st.caption(f"Policy: Lead Time L = {lt_d}d · Safety Stock SS = {ss_pt} · Static s = {int(rs['Static_s'])} vs. ML Dynamic s = {s_pt} · EOQ = {int(rs['EOQ'])}")

# =========================================================
# TAB 3: SHELF PROXIMITY (MARKET BASKET CORRELATION)
# =========================================================
with tab_prox:
    if pairs_df.empty:
        st.warning("Upload a multi-item basket CSV (`walmart_pos_transactions-v3.csv`) to compute correlations.")
    else:
        p1, p2 = st.columns([1.15, 1], gap="large")
        with p1:
            st.subheader("Co-Purchase Correlation Matrix (Top 12 High-Velocity SKUs)")
            top12 = master.head(12)["StockCode"].tolist()
            sub_c = corr_mat.loc[top12, top12].copy()
            lbls = [desc_map[c][:20] for c in top12]
            sub_c.index, sub_c.columns = lbls, lbls
            fig_hm = px.imshow(sub_c.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn", zmin=-0.25, zmax=0.8)
            fig_hm.update_layout(height=450, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=5, r=5, t=10, b=5), coloraxis_showscale=False)
            st.plotly_chart(fig_hm, use_container_width=True)

        with p2:
            st.subheader("Adjacent-Bay Recommender")
            sku_opts = (master["StockCode"] + " — " + master["Description"]).tolist()
            def_i = next((i for i, s in enumerate(sku_opts) if "Bread" in s or "FOODS_3_094" in s), 0)
            chosen_a = st.selectbox("If a customer buys X:", sku_opts, index=def_i)
            a_code = chosen_a.split(" — ")[0]
            sub_r = pairs_df[pairs_df["Anchor_SKU"] == a_code].sort_values("Confidence %", ascending=False).head(6)
            if sub_r.empty:
                st.info("No strong co-purchase pairs met the basket threshold for this SKU.")
            else:
                b0 = sub_r.iloc[0]
                st.success(f"Keep **{desc_map[a_code]}** next to **{b0['Companion_Item']}** — **{b0['Confidence %']}%** co-purchase rate (**Lift {b0['Lift']}×**, **r = {b0['Correlation r']}**).")
                fig_px = px.bar(
                    sub_r.sort_values("Confidence %", ascending=True),
                    x="Confidence %", y="Companion_Item", orientation="h", text="Confidence %",
                    color_discrete_sequence=["#4F8BF9"],
                )
                fig_px.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_px.update_xaxes(title="P(Buy Y | Bought X) %", range=[0, 95])
                fig_px.update_yaxes(title=None)
                st.plotly_chart(clean_fig(fig_px, height=320), use_container_width=True)

        with st.expander("View Top 40 Storewide Correlated Storage Rules", expanded=False):
            st.dataframe(
                pairs_df[["Anchor_Item", "Companion_Item", "Baskets", "Support %", "Confidence %", "Lift", "Correlation r", "Proximity Rule"]].head(40),
                use_container_width=True,
                hide_index=True,
            )

# =========================================================
# TAB 4: AI MODELS & VALIDATION (K-MEANS + FORECASTING)
# =========================================================
with tab_ml:
    m1, m2 = st.columns([1.2, 1], gap="large")

    with m1:
        st.subheader("Demand Forecasting — 73-Day Out-of-Sample Holdout")
        fig_hold = go.Figure()
        fig_hold.add_trace(go.Scatter(x=daily_holdout["Date"], y=daily_holdout["Actual"], name="Actual", line=dict(color="#4F8BF9", width=2.2)))
        fig_hold.add_trace(go.Scatter(x=daily_holdout["Date"], y=daily_holdout["ML_Forecast"], name="HistGradientBoosting", line=dict(color="#2ECC71", width=2.2)))
        fig_hold.add_trace(go.Scatter(x=daily_holdout["Date"], y=daily_holdout["Baseline_MA7"], name="7-Day MA", line=dict(color="#94A3B8", width=1.4, dash="dot")))
        fig_hold.update_yaxes(title="Daily Store Units")
        st.plotly_chart(clean_fig(fig_hold, height=310), use_container_width=True)

        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    with m2:
        st.subheader("K-Means Velocity Segmentation (k = 3)")
        fig_3d = px.scatter_3d(
            master, x="Total_Qty", y="Order_Frequency_Days", z="Daily_StdDev",
            color="AI_Cluster", hover_name="Description",
            color_discrete_map={"Class A": "#E74C3C", "Class B": "#F39C12", "Class C": "#4F8BF9"},
        )
        fig_3d.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig_3d, use_container_width=True)

        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(x=elbow_df["k"], y=elbow_df["Inertia"], name="Inertia", mode="lines+markers", line=dict(color="#4F8BF9", width=2.5)))
        fig_elbow.add_trace(go.Scatter(x=elbow_df["k"], y=elbow_df["Silhouette"], name="Silhouette", mode="lines+markers", yaxis="y2", line=dict(color="#2ECC71", width=2.5, dash="dot")))
        fig_elbow.update_layout(
            height=210, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis=dict(title="k", dtick=1, showgrid=False),
            yaxis=dict(title="WCSS", gridcolor="rgba(148,163,184,0.16)"),
            yaxis2=dict(title="Sil.", overlaying="y", side="right", range=[0, 1], showgrid=False),
            legend=dict(orientation="h", y=1.18, x=1, xanchor="right"),
        )
        st.plotly_chart(fig_elbow, use_container_width=True)

    with st.expander("Feature Importance & Single-SKU Forecast Inspector", expanded=False):
        ex_l, ex_r = st.columns([1, 1.3], gap="large")
        with ex_l:
            fig_fi = px.bar(fi_df.head(8).sort_values("Importance", ascending=True), x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#4F8BF9"])
            st.plotly_chart(clean_fig(fig_fi, height=280), use_container_width=True)
        with ex_r:
            fc_sku = st.selectbox("Inspect SKU Holdout", master["StockCode"] + " — " + master["Description"])
            sub_ts = sku_test_series[sku_test_series["StockCode"] == fc_sku.split(" — ")[0]].tail(45)
            fig_s = go.Figure()
            fig_s.add_trace(go.Scatter(x=sub_ts["Date"], y=sub_ts["Quantity_Sold"], name="Actual", line=dict(color="#4F8BF9", width=2)))
            fig_s.add_trace(go.Scatter(x=sub_ts["Date"], y=sub_ts["ML_Pred"], name="ML Forecast", line=dict(color="#2ECC71", width=2)))
            st.plotly_chart(clean_fig(fig_s, height=230), use_container_width=True)
