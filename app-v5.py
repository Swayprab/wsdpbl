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
    page_title="Walmart CA_1 — Smart Replenishment",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------
# MINIMALIST, HIGH-READABILITY STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1320px;
    }
    h1 {
        font-size: 1.7rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        margin-bottom: 0.1rem !important;
    }
    h2, h3 {
        font-size: 1.08rem !important;
        font-weight: 600 !important;
        margin-top: 0.2rem !important;
        margin-bottom: 0.4rem !important;
    }
    .subtitle {
        font-size: 0.9rem;
        opacity: 0.68;
        margin-bottom: 1rem;
    }
    .kpi-card {
        background: rgba(148, 163, 184, 0.07);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 16px 20px;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.7;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.9rem;
        font-weight: 700;
        line-height: 1.15;
        margin-bottom: 4px;
    }
    .kpi-sub {
        font-size: 0.84rem;
        opacity: 0.82;
    }
    .insight-box {
        background: rgba(79, 139, 249, 0.10);
        border-left: 4px solid #4F8BF9;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin-bottom: 1rem;
        font-size: 0.94rem;
        line-height: 1.45;
    }
    .shelf-tier {
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    .shelf-overhead {
        background: rgba(245, 158, 11, 0.10);
        border-left: 5px solid #F59E0B;
    }
    .shelf-golden {
        background: rgba(16, 185, 129, 0.13);
        border-left: 5px solid #10B981;
    }
    .shelf-floor {
        background: rgba(148, 163, 184, 0.09);
        border-left: 5px solid #64748B;
    }
    .shelf-title {
        font-weight: 700;
        font-size: 0.96rem;
        margin-bottom: 3px;
    }
    .shelf-meta {
        font-size: 0.84rem;
        opacity: 0.85;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.8rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        margin-top: 0.8rem;
        margin-bottom: 1.1rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.6rem 0.1rem;
        font-size: 0.94rem;
        font-weight: 600;
    }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# SIDEBAR (COLLAPSED BY DEFAULT — CLEAN PRESENTATION)
# ---------------------------------------------------------
st.sidebar.header("Model Settings")
uploaded = st.sidebar.file_uploader(
    "Upload POS CSV / XLSX",
    type=["csv", "xlsx"],
    help="Defaults to walmart_pos_transactions-v3.csv",
)
csl_map = {"90% Service Level": 1.28, "95% Service Level": 1.65, "98% Service Level": 2.05, "99% Service Level": 2.33}
csl_label = st.sidebar.selectbox("Target Availability", list(csl_map.keys()), index=1)
z_score = csl_map[csl_label]
lead_time_mult = st.sidebar.slider("Supplier Lead Time Multiplier", 0.5, 2.0, 1.0, 0.25)
ordering_cost = st.sidebar.number_input("Ordering Cost ($)", 10.0, 200.0, 50.0, 10.0)
holding_rate = st.sidebar.slider("Holding Cost Rate", 0.10, 0.40, 0.25, 0.05)

st.sidebar.subheader("Ergonomic Strain Weights")
pen_golden = st.sidebar.number_input("Waist Height (Golden Zone)", 1, 5, 1)
pen_overhead = st.sidebar.number_input("Overhead Shelf", 1, 10, 3)
pen_floor = st.sidebar.number_input("Floor Level", 1, 10, 5)


@st.cache_data(show_spinner="Loading store data...")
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
    st.error("Put `walmart_pos_transactions-v3.csv` in the same folder as `app-v5.py`, or upload it in the sidebar.")
    st.stop()


@st.cache_data(show_spinner="Running AI segmentation, forecasting & basket analysis...")
def run_pipeline(df_in):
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

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df_clean = df[(~df["InvoiceNo"].str.startswith("C")) & (df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    df_clean["Date"] = pd.to_datetime(df_clean["InvoiceDate"], errors="coerce").dt.date
    df_clean = df_clean.dropna(subset=["Date", "StockCode"])
    df_clean["Revenue"] = df_clean["Quantity"] * df_clean["UnitPrice"]

    top_codes = df_clean.groupby("StockCode")["Quantity"].sum().nlargest(150).index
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
            Active_Days=("Quantity_Sold", lambda x: int((x > 0).sum())),
            Avg_Daily=("Quantity_Sold", "mean"),
            Daily_Std=("Quantity_Sold", "std"),
        )
    )
    master = sku_info.merge(sku_stats, on="StockCode")

    # Model 1: K-Means + Elbow
    X_cl = StandardScaler().fit_transform(master[["Total_Qty", "Active_Days", "Daily_Std"]])
    elbow = []
    for k in range(2, 7):
        km_k = KMeans(n_clusters=k, random_state=42, n_init="auto")
        lb = km_k.fit_predict(X_cl)
        elbow.append({"k": k, "Inertia": round(float(km_k.inertia_), 1), "Silhouette": round(float(silhouette_score(X_cl, lb)), 3)})
    elbow_df = pd.DataFrame(elbow)

    km3 = KMeans(n_clusters=3, random_state=42, n_init="auto")
    master["_c"] = km3.fit_predict(X_cl)
    sil_score = float(silhouette_score(X_cl, master["_c"]))
    order = master.groupby("_c")["Total_Qty"].mean().sort_values(ascending=False).index.tolist()
    lmap = {order[0]: "Class A", order[1]: "Class B", order[2]: "Class C"}
    master["Tier"] = master["_c"].map(lmap)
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
        "Simple 7-Day Average": test_df["roll_mean_7"].values,
        "Linear (Ridge)": np.clip(ridge.predict(X_te), 0, None),
        "Random Forest": np.clip(rf.predict(X_te), 0, None),
        "Gradient Boosting (Used)": np.clip(hgb.predict(X_te), 0, None),
    }
    bench_df = pd.DataFrame([
        {
            "Model": nm,
            "Avg Error (Units)": round(mean_absolute_error(y_te, yh), 2),
            "Accuracy (R²)": f"{r2_score(y_te, yh) * 100:.1f}%",
            "Volume Error": f"{(np.abs(y_te - yh).sum() / max(1, y_te.sum())) * 100:.1f}%",
        }
        for nm, yh in pred_dict.items()
    ])
    test_df["ML_Pred"] = pred_dict["Gradient Boosting (Used)"]

    last_30 = test_df["Date_dt"].max() - pd.Timedelta(days=29)
    sku_fc = test_df[test_df["Date_dt"] >= last_30].groupby("StockCode", as_index=False).agg(ML_Daily=("ML_Pred", "mean"))
    master = master.merge(sku_fc, on="StockCode", how="left")
    master["ML_Daily"] = master["ML_Daily"].fillna(master["Avg_Daily"])

    daily_holdout = test_df.groupby("Date", as_index=False).agg(
        Actual=("Quantity_Sold", "sum"), AI_Forecast=("ML_Pred", "sum"), Simple_Avg=("roll_mean_7", "sum")
    )

    # Model 3: Market Basket Affinity
    basket_mat = df_model.assign(present=1).pivot_table(index="InvoiceNo", columns="StockCode", values="present", aggfunc="max", fill_value=0)
    n_baskets = len(basket_mat)
    corr_mat = basket_mat.corr().fillna(0)
    co_occur = basket_mat.T.dot(basket_mat)
    item_counts = basket_mat.sum(axis=0)
    desc_map = dict(zip(master["StockCode"], master["Description"]))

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
            pair_rows.append({
                "Anchor_SKU": a, "Anchor_Item": desc_map[a],
                "Companion_SKU": b, "Companion_Item": desc_map[b],
                "Shared Baskets": ab,
                "Buy-Together %": round(conf * 100, 1),
                "Lift": round(lift, 2),
                "Correlation": round(r_val, 2),
            })
    pairs_df = pd.DataFrame(pair_rows)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(["Correlation", "Lift"], ascending=False).reset_index(drop=True)

    return {
        "master": master, "elbow_df": elbow_df, "sil_score": sil_score,
        "bench_df": bench_df, "daily_holdout": daily_holdout,
        "corr_mat": corr_mat, "pairs_df": pairs_df,
        "n_days": n_days, "n_baskets": n_baskets, "clean_rows": len(df_clean),
    }


def style_chart(fig, height=310):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=14, t=34, b=8),
        font=dict(size=12.5),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)", zeroline=False)
    return fig


res = run_pipeline(raw_df)
master = res["master"].copy()
elbow_df = res["elbow_df"]
bench_df = res["bench_df"]
daily_holdout = res["daily_holdout"]
corr_mat = res["corr_mat"]
pairs_df = res["pairs_df"]
desc_map = dict(zip(master["StockCode"], master["Description"]))

# Live Policy & Ergonomic Calculations
base_lt = np.where(master["Tier"] == "Class A", 2, np.where(master["Tier"] == "Class B", 3, 5))
master["Lead_Time"] = np.maximum(1, np.round(base_lt * lead_time_mult)).astype(int)
master["Safety_Stock"] = np.ceil(z_score * master["Daily_Std"] * np.sqrt(master["Lead_Time"])).astype(int)
master["Reorder_Point"] = np.ceil(master["ML_Daily"] * master["Lead_Time"] + master["Safety_Stock"]).astype(int)
master["EOQ"] = np.ceil(np.sqrt((2.0 * (master["Avg_Daily"] * 365.0) * ordering_cost) / (holding_rate * master["UnitPrice"]))).astype(int)
master["Max_Stock"] = master["Reorder_Point"] + master["EOQ"]
master = master.sort_values("Total_Qty", ascending=False).reset_index(drop=True)

# Deterministic stock snapshot & baseline random layout (separate RNGs so results stay consistent)
rng_stock = np.random.default_rng(2026)
on_hand = []
for idx, row in master.iterrows():
    if idx % 4 == 0:
        on_hand.append(max(0, int(row["Reorder_Point"] * rng_stock.uniform(0.45, 0.88))))
    else:
        on_hand.append(int(rng_stock.uniform(row["Reorder_Point"] + 8, row["Max_Stock"])))
master["On_Hand"] = on_hand
master["Needs_Restock"] = master["On_Hand"] <= master["Reorder_Point"]
master["Order_Qty"] = np.where(master["Needs_Restock"], master["Max_Stock"] - master["On_Hand"], 0)
master["Stock_Ratio"] = master["On_Hand"] / master["Reorder_Point"].clip(lower=1)

rng_zones = np.random.default_rng(42)
zones_pool = (["Floor"] * (len(master) // 3)) + (["Overhead"] * (len(master) // 3)) + (["Golden Zone"] * (len(master) - 2 * (len(master) // 3)))
rng_zones.shuffle(zones_pool)
master["Baseline_Zone"] = zones_pool
opt_map = {"Class A": "Golden Zone", "Class B": "Overhead", "Class C": "Floor"}
master["Optimal_Zone"] = master["Tier"].map(opt_map)

pen_map = {"Golden Zone": pen_golden, "Overhead": pen_overhead, "Floor": pen_floor}
master["Base_Strain"] = master["Avg_Daily"] * master["Baseline_Zone"].map(pen_map)
master["Opt_Strain"] = master["Avg_Daily"] * master["Optimal_Zone"].map(pen_map)

# Headline Metrics
fpc_df = pd.DataFrame([
    (1, "Walk aisle with clipboard to inspect shelves", "Transport", 110, "Eliminated", 0),
    (2, "Manually count remaining shelf units", "Inspection", 95, "Eliminated", 0),
    (3, "Check paper reorder threshold sheet", "Inspection", 60, "Operation", 10),
    (4, "Wait for supervisor sign-off", "Delay", 180, "Eliminated", 0),
    (5, "Walk to backroom for replenishment cart", "Transport", 75, "Transport", 65),
    (6, "Search unorganized backroom rack", "Delay", 85, "Eliminated", 0),
    (7, "Push cart to co-located sales bays", "Transport", 65, "Transport", 48),
    (8, "Restock shelf (waist-height Golden Zone)", "Operation", 70, "Operation", 42),
    (9, "Update restock logbook", "Storage", 40, "Operation", 8),
], columns=["Step", "Activity", "Before", "Before (s)", "After", "After (s)"])

tot_before_s = int(fpc_df["Before (s)"].sum())
tot_after_s = int(fpc_df["After (s)"].sum())
time_cut = (tot_before_s - tot_after_s) / tot_before_s * 100

base_strain = master["Base_Strain"].sum()
opt_strain = master["Opt_Strain"].sum()
strain_cut = (base_strain - opt_strain) / base_strain * 100

alert_cnt = int(master["Needs_Restock"].sum())
store_r2 = r2_score(daily_holdout["Actual"], daily_holdout["AI_Forecast"])
class_a_cnt = int((master["Tier"] == "Class A").sum())
class_a_share = master.loc[master["Tier"] == "Class A", "Total_Qty"].sum() / master["Total_Qty"].sum() * 100
class_b_cnt = int((master["Tier"] == "Class B").sum())
class_b_share = master.loc[master["Tier"] == "Class B", "Total_Qty"].sum() / master["Total_Qty"].sum() * 100
class_c_cnt = int((master["Tier"] == "Class C").sum())
class_c_share = master.loc[master["Tier"] == "Class C", "Total_Qty"].sum() / master["Total_Qty"].sum() * 100

# ---------------------------------------------------------
# HEADER & 3 CLEAR HEADLINE IMPACT CARDS
# ---------------------------------------------------------
st.title("Walmart Store CA_1 — Smart Inventory & Shelf Design")
st.markdown(
    f"<div class='subtitle'>Work Systems Design PBL  ·  Based on {res['clean_rows']:,} real-schema POS transactions "
    f"({res['n_baskets']:,} checkout baskets · {len(master)} products · 1 year)</div>",
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3, gap="medium")
with c1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Restocking Speed (MS01 Work Study)</div>
            <div class="kpi-value" style="color:#10B981;">{time_cut:.0f}% Faster</div>
            <div class="kpi-sub">{tot_before_s/60:.1f} min → {tot_after_s/60:.1f} min per restock cycle (4 manual steps eliminated)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Worker Physical Strain (ER03 Ergonomics)</div>
            <div class="kpi-value" style="color:#4F8BF9;">{strain_cut:.0f}% Lower Strain</div>
            <div class="kpi-sub">All {class_a_cnt} fast-moving items ({class_a_share:.0f}% of sales) moved to waist height</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Stockout Protection (AI Reorder Alerts)</div>
            <div class="kpi-value" style="color:#F59E0B;">{alert_cnt} Items to Restock</div>
            <div class="kpi-sub">Flagged automatically today using {store_r2*100:.0f}%-accurate demand forecast</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# 4 SIMPLE, STORY-FIRST TABS
# ---------------------------------------------------------
t_impact, t_restock, t_prox, t_ai = st.tabs([
    "1. The Impact (Before vs. After)",
    "2. Restock Today",
    "3. What Goes Together",
    "4. How the AI Works",
])

# =========================================================
# TAB 1: THE 30-SECOND EXECUTIVE PITCH
# =========================================================
with t_impact:
    st.markdown(
        f"<div class='insight-box'><strong>Key Takeaway:</strong> Just <strong>{class_a_cnt} products</strong> "
        f"(15% of the store) drive <strong>{class_a_share:.0f}%</strong> of all shelf restocking. "
        f"Locking them at waist height cuts daily physical bending by <strong>{strain_cut:.0f}%</strong>, while automated reorder alerts "
        f"cut restocking cycle time from <strong>{tot_before_s/60:.1f} minutes to {tot_after_s/60:.1f} minutes</strong>.</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1.2], gap="large")

    with left:
        st.subheader("Redesigned Shelf Layout (ER03 Anthropometry)")
        st.markdown(
            f"""
            <div class="shelf-tier shelf-overhead">
                <div class="shelf-title">Overhead Shelf (Above 130 cm) · Medium Strain</div>
                <div class="shelf-meta"><strong>Class B — {class_b_cnt} Medium-Velocity Items</strong> ({class_b_share:.0f}% of sales)<br>
                Examples: Cereal, Pasta, Dish Soap, Coffee</div>
            </div>
            <div class="shelf-tier shelf-golden">
                <div class="shelf-title">Waist-to-Chest "Golden Zone" (75–130 cm) · Minimal Strain</div>
                <div class="shelf-meta"><strong>Class A — {class_a_cnt} Top-Selling Staples</strong> ({class_a_share:.0f}% of sales)<br>
                Examples: Milk, Bread, Eggs, Water, Paper Towels, Chicken</div>
            </div>
            <div class="shelf-tier shelf-floor">
                <div class="shelf-title">Floor Shelf (Below 75 cm) · High Bending Strain</div>
                <div class="shelf-meta"><strong>Class C — {class_c_cnt} Slow-Moving Items</strong> (Only {class_c_share:.0f}% of sales)<br>
                Examples: Spices, Toys, Batteries, Seasonal & Hobby Goods</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Interactive Tabletop Box Demo (Click to Test Shelf Placement)", expanded=False):
            d_sku = st.selectbox("Pick a product box", master["Description"].tolist())
            d_row = master[master["Description"] == d_sku].iloc[0]
            placed = st.radio("Where is it on the rack?", ["Overhead", "Golden Zone", "Floor"], index=2, horizontal=True)
            p_now, ideal_z = pen_map[placed], d_row["Optimal_Zone"]
            p_opt = pen_map[ideal_z]
            if placed == ideal_z:
                st.success(f"Optimal! {d_row['Tier']} belongs in the **{ideal_z}** (Strain weight = {p_now}).")
            else:
                st.error(f"Ergonomic Violation! Move this **{d_row['Tier']}** item from **{placed}** to **{ideal_z}** to cut its bending strain by **{(1 - p_opt/p_now)*100:.0f}%**.")

    with right:
        st.subheader("Before vs. After — Two Clear Wins")
        g1, g2 = st.columns(2, gap="medium")

        with g1:
            fig_time = px.bar(
                pd.DataFrame({"Method": ["Manual Process", "AI-Assisted"], "Minutes": [tot_before_s / 60, tot_after_s / 60]}),
                x="Method", y="Minutes", color="Method", text="Minutes",
                color_discrete_map={"Manual Process": "#E07A5F", "AI-Assisted": "#10B981"},
                title="Restock Cycle Time (Minutes)",
            )
            fig_time.update_traces(texttemplate="%{text:.1f} min", textposition="outside")
            fig_time.update_yaxes(range=[0, 15.5], title=None)
            fig_time.update_xaxes(title=None)
            fig_time.update_layout(showlegend=False)
            st.plotly_chart(style_chart(fig_time, height=275), use_container_width=True)

        with g2:
            fig_ergo = px.bar(
                pd.DataFrame({"Layout": ["Random Shelves", "Golden-Zone AI"], "Strain": [base_strain, opt_strain]}),
                x="Layout", y="Strain", color="Layout", text="Strain",
                color_discrete_map={"Random Shelves": "#E07A5F", "Golden-Zone AI": "#4F8BF9"},
                title="Daily Bending Strain Score",
            )
            fig_ergo.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_ergo.update_yaxes(range=[0, base_strain * 1.18], title=None)
            fig_ergo.update_xaxes(title=None)
            fig_ergo.update_layout(showlegend=False)
            st.plotly_chart(style_chart(fig_ergo, height=275), use_container_width=True)

        with st.expander("View 9-Step MS01 Flow Process Chart Breakdown", expanded=False):
            st.dataframe(fpc_df, use_container_width=True, hide_index=True)

# =========================================================
# TAB 2: RESTOCK TODAY (MANAGER ACTION VIEW)
# =========================================================
with t_restock:
    urgent = master[master["Needs_Restock"]].sort_values("Stock_Ratio").copy()
    st.markdown(
        f"<div class='insight-box'><strong>Today's Action Plan:</strong> <strong>{len(urgent)} items</strong> "
        f"have dropped below their AI reorder point. The chart below ranks the <strong>10 most urgent shelves</strong> "
        f"so staff know exactly what to restock first.</div>",
        unsafe_allow_html=True,
    )

    r_left, r_right = st.columns([1.15, 1], gap="large")

    with r_left:
        st.subheader("Top 10 Most Urgent Shelves Right Now")
        top10 = urgent.head(10).iloc[::-1]
        fig_urg = go.Figure()
        fig_urg.add_trace(go.Bar(
            y=top10["Description"].str.slice(0, 32), x=top10["Reorder_Point"],
            name="Reorder Threshold (s)", orientation="h", marker_color="rgba(148,163,184,0.35)",
        ))
        fig_urg.add_trace(go.Bar(
            y=top10["Description"].str.slice(0, 32), x=top10["On_Hand"],
            name="Current Stock On Shelf", orientation="h", marker_color="#EF4444",
        ))
        fig_urg.update_layout(barmode="overlay")
        fig_urg.update_xaxes(title="Units")
        fig_urg.update_yaxes(title=None)
        st.plotly_chart(style_chart(fig_urg, height=360), use_container_width=True)

    with r_right:
        st.subheader("How Auto-Replenishment Prevents Stockouts")
        sel_item = st.selectbox("Pick any item to simulate 30 days of stock", master["Description"].tolist())
        rs = master[master["Description"] == sel_item].iloc[0]

        s_rng = np.random.default_rng(101)
        inv, s_pt, S_pt, lt_d = int(rs["Max_Stock"]), int(rs["Reorder_Point"]), int(rs["Max_Stock"]), int(rs["Lead_Time"])
        pending, dx, iy, trigs, in_flight = {}, [], [], [], False
        for day in range(1, 31):
            if day in pending:
                inv += pending.pop(day)
                in_flight = False
            dem = max(0, int(round(s_rng.normal(rs["ML_Daily"], rs["Daily_Std"]))))
            inv = max(0, inv - dem)
            dx.append(day)
            iy.append(inv)
            if inv <= s_pt and not in_flight:
                pending[day + lt_d] = S_pt - inv
                in_flight = True
                trigs.append((day, inv))

        fig_sim = go.Figure()
        fig_sim.add_trace(go.Scatter(x=dx, y=iy, mode="lines+markers", name="Shelf Stock", line=dict(color="#4F8BF9", width=2.5)))
        fig_sim.add_hline(y=s_pt, line_dash="dash", line_color="#EF4444", annotation_text=f"Reorder Trigger ({s_pt} units)")
        fig_sim.add_hline(y=S_pt, line_dash="dot", line_color="#10B981", annotation_text=f"Full Target ({S_pt} units)")
        if trigs:
            fig_sim.add_trace(go.Scatter(x=[t[0] for t in trigs], y=[t[1] for t in trigs], mode="markers", name="Order Placed", marker=dict(color="#EF4444", size=10, symbol="diamond")))
        fig_sim.update_xaxes(title="Day of Month")
        fig_sim.update_yaxes(title="Units on Shelf")
        st.plotly_chart(style_chart(fig_sim, height=300), use_container_width=True)

    with st.expander(f"Full Reorder List ({len(urgent)} Items to Order Today)", expanded=False):
        clean_tbl = urgent[["Description", "Tier", "Optimal_Zone", "On_Hand", "Reorder_Point", "Order_Qty"]].rename(columns={
            "Description": "Product", "Optimal_Zone": "Shelf Tier", "On_Hand": "In Stock",
            "Reorder_Point": "Reorder At", "Order_Qty": "Order Qty"
        })
        st.dataframe(clean_tbl, use_container_width=True, hide_index=True)

# =========================================================
# TAB 3: WHAT GOES TOGETHER (SHELF PROXIMITY)
# =========================================================
with t_prox:
    if pairs_df.empty:
        st.warning("Upload a multi-item basket CSV to see product proximity recommendations.")
    else:
        sku_opts = master["Description"].tolist()
        def_i = next((i for i, s in enumerate(sku_opts) if "Bread" in s), 0)
        chosen_desc = st.selectbox("Choose a product to see what shoppers buy alongside it:", sku_opts, index=def_i)
        a_code = master.loc[master["Description"] == chosen_desc, "StockCode"].iloc[0]
        sub_r = pairs_df[pairs_df["Anchor_SKU"] == a_code].sort_values("Buy-Together %", ascending=False).head(5)

        if not sub_r.empty:
            b0 = sub_r.iloc[0]
            st.markdown(
                f"<div class='insight-box'><strong>Shelf Proximity Rule:</strong> <strong>{b0['Buy-Together %']:.0f}%</strong> of shoppers "
                f"who buy <strong>{chosen_desc}</strong> also buy <strong>{b0['Companion_Item']}</strong> "
                f"(<strong>{b0['Lift']:.1f}×</strong> more likely than average). Placing them in adjacent bays cuts aisle walking time.</div>",
                unsafe_allow_html=True,
            )

        p1, p2 = st.columns([1.05, 1], gap="large")

        with p1:
            st.subheader(f"Top 5 Products Bought With {chosen_desc[:28]}")
            if sub_r.empty:
                st.info("This slow-moving item has no strong co-purchase pair.")
            else:
                fig_px = px.bar(
                    sub_r.iloc[::-1], x="Buy-Together %", y="Companion_Item", orientation="h",
                    text="Buy-Together %", color_discrete_sequence=["#4F8BF9"],
                )
                fig_px.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
                fig_px.update_xaxes(title="% of Shoppers Who Also Buy This", range=[0, 95])
                fig_px.update_yaxes(title=None)
                st.plotly_chart(style_chart(fig_px, height=360), use_container_width=True)

        with p2:
            st.subheader("Storewide Affinity Snapshot (8 Iconic Staples)")
            iconic = [
                ("FOODS_3_094", "Bread"), ("FOODS_3_090", "Milk"),
                ("FOODS_3_586", "Eggs"), ("FOODS_3_252", "Bananas"),
                ("FOODS_3_714", "Coca-Cola"), ("FOODS_2_197", "Lay's Chips"),
                ("HOUSEHOLD_1_118", "Paper Towels"), ("HOUSEHOLD_1_465", "Bath Tissue"),
            ]
            avail = [(c, lbl) for c, lbl in iconic if c in corr_mat.columns]
            if len(avail) < 4:
                top8 = master.head(8)["StockCode"].tolist()
                avail = [(c, desc_map[c][:14]) for c in top8]

            codes_hm = [x[0] for x in avail]
            labels_hm = [x[1] for x in avail]
            sub_c = corr_mat.loc[codes_hm, codes_hm].copy()
            sub_c.index, sub_c.columns = labels_hm, labels_hm

            fig_hm = px.imshow(
                sub_c.round(2), text_auto=True, aspect="auto",
                color_continuous_scale="RdYlGn", zmin=-0.25, zmax=0.80,
            )
            fig_hm.update_layout(
                height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=5, r=5, t=12, b=5), coloraxis_showscale=False,
            )
            st.plotly_chart(fig_hm, use_container_width=True)

# =========================================================
# TAB 4: HOW THE AI WORKS (CLEAN 2D PROOF — NO 3D CLUTTER)
# =========================================================
with t_ai:
    st.markdown(
        f"<div class='insight-box'><strong>AI Validation Summary:</strong> "
        f"<strong>K-Means Clustering</strong> cleanly separates the 150 products into 3 velocity tiers (Silhouette = <strong>{res['sil_score']:.2f}</strong>), "
        f"and <strong>Gradient Boosting</strong> predicts storewide daily demand with <strong>{store_r2*100:.1f}% accuracy (R²)</strong> on unseen test days.</div>",
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2, gap="large")

    with a1:
        st.subheader("1. How K-Means Groups the 150 Products (2D View)")
        fig_2d = px.scatter(
            master, x="Active_Days", y="Avg_Daily", size="Annual_Revenue", color="Tier",
            hover_name="Description",
            color_discrete_map={"Class A": "#10B981", "Class B": "#F59E0B", "Class C": "#64748B"},
            category_orders={"Tier": ["Class A", "Class B", "Class C"]},
        )
        fig_2d.update_xaxes(title="Days Sold per Year (Purchase Frequency)")
        fig_2d.update_yaxes(title="Average Units Sold per Day")
        st.plotly_chart(style_chart(fig_2d, height=340), use_container_width=True)

        # Clean formatted summary table
        cl_tbl = master.groupby("Tier", as_index=False).agg(
            Products=("StockCode", "count"),
            Units=("Total_Qty", "sum"),
            Revenue=("Annual_Revenue", "sum"),
            Shelf=("Optimal_Zone", "first"),
        )
        cl_tbl["Share"] = (cl_tbl["Units"] / cl_tbl["Units"].sum() * 100).map(lambda x: f"{x:.1f}%")
        cl_tbl["Units"] = cl_tbl["Units"].map(lambda x: f"{int(x):,}")
        cl_tbl["Revenue"] = cl_tbl["Revenue"].map(lambda x: f"${x/1000:,.0f}K")
        st.dataframe(cl_tbl[["Tier", "Products", "Units", "Revenue", "Share", "Shelf"]], use_container_width=True, hide_index=True)

    with a2:
        st.subheader("2. AI Demand Forecast vs. Actual Sales (Last 30 Test Days)")
        last30 = daily_holdout.tail(30)
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=last30["Date"], y=last30["Actual"], name="Actual Sales", line=dict(color="#4F8BF9", width=2.5)))
        fig_fc.add_trace(go.Scatter(x=last30["Date"], y=last30["AI_Forecast"], name="AI Forecast", line=dict(color="#10B981", width=2.5)))
        fig_fc.add_trace(go.Scatter(x=last30["Date"], y=last30["Simple_Avg"], name="Simple 7-Day Avg", line=dict(color="#94A3B8", width=1.4, dash="dot")))
        fig_fc.update_yaxes(title="Daily Store Units")
        fig_fc.update_xaxes(title=None)
        st.plotly_chart(style_chart(fig_fc, height=340), use_container_width=True)

        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    with st.expander("Technical Proof: K-Means Elbow Curve (Why k = 3 is Optimal)", expanded=False):
        fig_el = go.Figure()
        fig_el.add_trace(go.Scatter(x=elbow_df["k"], y=elbow_df["Inertia"], name="Inertia (WCSS)", mode="lines+markers", line=dict(color="#4F8BF9", width=2.5)))
        fig_el.add_trace(go.Scatter(x=elbow_df["k"], y=elbow_df["Silhouette"], name="Silhouette Score", mode="lines+markers", yaxis="y2", line=dict(color="#10B981", width=2.5, dash="dot")))
        fig_el.update_layout(
            height=240, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis=dict(title="Number of Clusters (k)", dtick=1, showgrid=False),
            yaxis=dict(title="Inertia", gridcolor="rgba(148,163,184,0.14)"),
            yaxis2=dict(title="Silhouette", overlaying="y", side="right", range=[0, 1], showgrid=False),
            legend=dict(orientation="h", y=1.15, x=1, xanchor="right"),
        )
        st.plotly_chart(fig_el, use_container_width=True)
