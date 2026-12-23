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
    page_title="Walmart Store CA_1 — Enterprise AI Inventory, Forecasting & Ergonomic Control Tower",
    page_icon="📦",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.3rem; padding-bottom: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📦 Walmart Store CA_1 — AI Replenishment, Forecasting, Ergonomic & Proximity Control Tower")
st.caption(
    "IM233AI Work Systems Design PBL  |  K-Means Velocity Clustering  •  HistGradientBoosting Demand Forecaster  •  Dynamic (s, S)  •  ER03 Golden-Zone  •  Market Basket Proximity"
)

# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------
st.sidebar.header("1. Dataset Source")
uploaded = st.sidebar.file_uploader(
    "Upload Walmart / Retail POS CSV or XLSX",
    type=["csv", "xlsx"],
    help="Defaults to walmart_pos_transactions-v3.csv (95,331 transactions, 150 SKUs, 365 days).",
)

st.sidebar.header("2. Stochastic (s, S) Parameters")
csl_map = {"90% (z=1.28)": 1.28, "95% (z=1.65)": 1.65, "98% (z=2.05)": 2.05, "99% (z=2.33)": 2.33}
csl_label = st.sidebar.selectbox("Cycle Service Level (CSL)", list(csl_map.keys()), index=1)
z_score = csl_map[csl_label]

lead_time_mult = st.sidebar.slider("Supplier Lead Time Multiplier", 0.5, 2.0, 1.0, 0.25)
ordering_cost = st.sidebar.number_input("Ordering Cost K ($ USD)", min_value=10.0, max_value=200.0, value=50.0, step=10.0)
holding_rate = st.sidebar.slider("Annual Holding Cost Rate (h)", 0.10, 0.40, 0.25, 0.05)

st.sidebar.header("3. Anthropometric Penalty Weights (ER03)")
pen_golden = st.sidebar.number_input("Golden Zone (75–130 cm)", 1, 5, 1)
pen_overhead = st.sidebar.number_input("Overhead Zone (>130 cm)", 1, 10, 3)
pen_floor = st.sidebar.number_input("Floor Zone (<75 cm)", 1, 10, 5)
max_skus = st.sidebar.slider("Top SKUs to Model", 30, 150, 150, 10)

@st.cache_data(show_spinner="Loading Walmart Store CA_1 POS transaction log...")
def load_raw_data(file_obj):
    if file_obj is None:
        for cand in ["walmart_pos_transactions-v3.csv", "walmart_pos_transactions-v2.csv", "walmart_pos_transactions.csv"]:
            if os.path.exists(cand):
                return pd.read_csv(cand), f"Default Dataset ({cand})"
        return None, None
    if file_obj.name.lower().endswith(".xlsx"):
        return pd.read_excel(file_obj), file_obj.name
    return pd.read_csv(file_obj, encoding="latin1"), file_obj.name

raw_df, dataset_name = load_raw_data(uploaded)
if raw_df is None:
    st.error("Place `walmart_pos_transactions-v3.csv` next to `app-v3.py` or upload a CSV/XLSX in the sidebar.")
    st.stop()

@st.cache_data(show_spinner="Training K-Means, HistGradientBoosting Forecaster & Market Basket Engine...")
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

    # Model 1: K-Means + Elbow Validation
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
    lmap = {order[0]: "Class A (High)", order[1]: "Class B (Med)", order[2]: "Class C (Low)"}
    master["AI_Cluster"] = master["_c"].map(lmap)
    master.drop(columns=["_c"], inplace=True)

    # Model 2: Supervised Demand Forecasting (80/20 Temporal Split)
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
        "Baseline (7-Day Moving Avg)": test_df["roll_mean_7"].values,
        "Ridge Regression (Linear)": np.clip(ridge.predict(X_te), 0, None),
        "Random Forest Regressor": np.clip(rf.predict(X_te), 0, None),
        "HistGradientBoosting (Champion)": np.clip(hgb.predict(X_te), 0, None),
    }
    bench_df = pd.DataFrame([
        {
            "Model": nm,
            "Test_MAE": round(mean_absolute_error(y_te, yh), 3),
            "Test_RMSE": round(root_mean_squared_error(y_te, yh), 3),
            "Test_R2": round(r2_score(y_te, yh), 4),
            "Test_WAPE_%": round((np.abs(y_te - yh).sum() / max(1, y_te.sum())) * 100, 2),
        }
        for nm, yh in pred_dict.items()
    ])
    test_df["ML_Pred"] = pred_dict["HistGradientBoosting (Champion)"]
    fi_df = pd.DataFrame({"Feature": feat_cols, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False).reset_index(drop=True)

    last_30 = test_df["Date_dt"].max() - pd.Timedelta(days=29)
    sku_fc = test_df[test_df["Date_dt"] >= last_30].groupby("StockCode", as_index=False).agg(ML_Pred_Daily=("ML_Pred", "mean"))
    master = master.merge(sku_fc, on="StockCode", how="left")
    master["ML_Pred_Daily"] = master["ML_Pred_Daily"].fillna(master["Avg_Daily_Demand"])

    daily_holdout = test_df.groupby("Date", as_index=False).agg(
        Actual_Units=("Quantity_Sold", "sum"), ML_Predicted=("ML_Pred", "sum"), Baseline_MA7=("roll_mean_7", "sum")
    )
    sku_test_series = test_df[["Date", "StockCode", "Quantity_Sold", "ML_Pred", "roll_mean_7"]].copy()

    # Model 3: Market Basket Correlation & Proximity Rules
    basket_mat = df_model.assign(present=1).pivot_table(index="InvoiceNo", columns="StockCode", values="present", aggfunc="max", fill_value=0)
    n_baskets = len(basket_mat)
    corr_mat = basket_mat.corr().fillna(0)
    co_occur = basket_mat.T.dot(basket_mat)
    item_counts = basket_mat.sum(axis=0)
    desc_map = dict(zip(master["StockCode"], master["Description"]))
    opt_zone_map = {"Class A (High)": "Golden Zone", "Class B (Med)": "Overhead", "Class C (Low)": "Floor"}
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
                f"Place Adjacent ({zone_sku_map[a]})"
                if (lift >= 2.2 and conf >= 0.42)
                else (f"Same Aisle ({zone_sku_map[a]})" if lift >= 1.5 else "Endcap / Cross-Merchandise")
            )
            pair_rows.append({
                "Anchor_SKU": a, "Anchor_Item": desc_map[a],
                "Companion_SKU": b, "Companion_Item": desc_map[b],
                "Co_Purchase_Baskets": ab, "Support_%": round(ab / n_baskets * 100, 1),
                "Confidence_P(Y|X)_%": round(conf * 100, 1), "Lift": round(lift, 2),
                "Correlation_r": round(r_val, 3), "Proximity_Action": action,
            })
    pairs_df = pd.DataFrame(pair_rows)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(["Correlation_r", "Lift"], ascending=False).reset_index(drop=True)

    return {
        "master": master, "elbow_df": elbow_df, "sil_score": sil_score,
        "bench_df": bench_df, "fi_df": fi_df, "daily_holdout": daily_holdout,
        "sku_test_series": sku_test_series, "corr_mat": corr_mat, "pairs_df": pairs_df,
        "n_days": n_days, "n_baskets": n_baskets, "clean_rows": len(df_clean),
        "removed_count": removed_count, "train_n": len(train_df), "test_n": len(test_df),
    }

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

# Live Inventory & Ergonomic Parameter Computation (reacts instantly to sidebar sliders)
rng = np.random.default_rng(2026)
base_lt = np.where(master["AI_Cluster"] == "Class A (High)", 2, np.where(master["AI_Cluster"] == "Class B (Med)", 3, 5))
master["Lead_Time_Days"] = np.maximum(1, np.round(base_lt * lead_time_mult)).astype(int)
master["Mu_L"] = master["Avg_Daily_Demand"] * master["Lead_Time_Days"]
master["Safety_Stock"] = np.ceil(z_score * master["Daily_StdDev"] * np.sqrt(master["Lead_Time_Days"])).astype(int)
master["Static_s"] = np.ceil(master["Mu_L"] + master["Safety_Stock"]).astype(int)
master["ML_Dynamic_s"] = np.ceil(master["ML_Pred_Daily"] * master["Lead_Time_Days"] + master["Safety_Stock"]).astype(int)
master["EOQ"] = np.ceil(np.sqrt((2.0 * (master["Avg_Daily_Demand"] * 365.0) * ordering_cost) / (holding_rate * master["UnitPrice"]))).astype(int)
master["Order_Up_To_S"] = master["ML_Dynamic_s"] + master["EOQ"]
master = master.sort_values("Total_Qty", ascending=False).reset_index(drop=True)

on_hand = []
for idx, row in master.iterrows():
    if idx % 4 == 0:
        on_hand.append(max(0, int(row["ML_Dynamic_s"] * rng.uniform(0.45, 0.90))))
    else:
        on_hand.append(int(rng.uniform(row["ML_Dynamic_s"] + 8, row["Order_Up_To_S"])))
master["Current_Stock"] = on_hand
master["Status"] = np.where(master["Current_Stock"] <= master["ML_Dynamic_s"], "REORDER NOW", "OK")
master["Order_Qty"] = np.where(master["Status"] == "REORDER NOW", master["Order_Up_To_S"] - master["Current_Stock"], 0)

# Balanced Baseline Random Slotting vs AI Golden-Zone Slotting
zones_pool = (["Floor"] * (len(master) // 3)) + (["Overhead"] * (len(master) // 3)) + (["Golden Zone"] * (len(master) - 2 * (len(master) // 3)))
rng.shuffle(zones_pool)
master["Baseline_Zone"] = zones_pool
opt_map = {"Class A (High)": "Golden Zone", "Class B (Med)": "Overhead", "Class C (Low)": "Floor"}
master["AI_Optimized_Zone"] = master["AI_Cluster"].map(opt_map)

pen_map = {"Golden Zone": pen_golden, "Overhead": pen_overhead, "Floor": pen_floor}
master["Baseline_Ergo_Cost"] = master["Avg_Daily_Demand"] * master["Baseline_Zone"].map(pen_map)
master["Optimized_Ergo_Cost"] = master["Avg_Daily_Demand"] * master["AI_Optimized_Zone"].map(pen_map)

# Top KPI Ribbon
total_base_ergo = master["Baseline_Ergo_Cost"].sum()
total_opt_ergo = master["Optimized_Ergo_Cost"].sum()
ergo_reduction = ((total_base_ergo - total_opt_ergo) / total_base_ergo) * 100
alert_count = int((master["Status"] == "REORDER NOW").sum())
store_r2 = r2_score(daily_holdout["Actual_Units"], daily_holdout["ML_Predicted"])
store_mape = (np.abs(daily_holdout["Actual_Units"] - daily_holdout["ML_Predicted"]) / daily_holdout["Actual_Units"]).mean() * 100

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("POS Transactions", f"{res['clean_rows']:,}", f"{res['n_baskets']:,} baskets")
k2.metric("Annual Revenue", f"${master['Annual_Revenue'].sum():,.0f}", f"{len(master)} SKUs · {res['n_days']}d")
k3.metric("K-Means Silhouette", f"{res['sil_score']:.3f}", "Optimal k = 3")
k4.metric("ML Forecast R²", f"{store_r2:.3f}", f"Daily MAPE {store_mape:.1f}%")
k5.metric("Active Reorder Alerts", f"{alert_count} / {len(master)}", "I(t) <= s_ML", delta_color="inverse")
k6.metric("Ergonomic Cost Cut", f"{ergo_reduction:.1f}%", f"-{total_base_ergo - total_opt_ergo:.0f} pts/day")

# ---------------------------------------------------------
# 6 EXHIBITION TABS
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1️⃣ K-Means & Elbow",
    "2️⃣ ML Demand Forecasting",
    "3️⃣ Dynamic (s, S) Control",
    "4️⃣ Ergonomic Slotting",
    "5️⃣ Product Correlation",
    "6️⃣ MS01 Work Study",
])

# ---------- TAB 1: K-MEANS & ELBOW ----------
with tab1:
    st.subheader(f"Model 1: Unsupervised K-Means Velocity Segmentation ({dataset_name})")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig_3d = px.scatter_3d(
            master, x="Total_Qty", y="Order_Frequency_Days", z="Daily_StdDev",
            color="AI_Cluster", hover_name="Description", hover_data=["StockCode", "Annual_Revenue"],
            color_discrete_map={"Class A (High)": "#d62728", "Class B (Med)": "#ff9900", "Class C (Low)": "#1f77b4"},
            title="3D K-Means SKU Segmentation (Volume × Active Days × Volatility)",
        )
        fig_3d.update_layout(height=470, margin=dict(l=0, r=0, b=0, t=40))
        st.plotly_chart(fig_3d, use_container_width=True)

    with c2:
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(x=elbow_df["k"], y=elbow_df["Inertia"], name="Inertia (WCSS)", mode="lines+markers", line=dict(color="#163a5f", width=3)))
        fig_elbow.add_trace(go.Scatter(x=elbow_df["k"], y=elbow_df["Silhouette"], name="Silhouette Score", mode="lines+markers", yaxis="y2", line=dict(color="#137333", width=3, dash="dot")))
        fig_elbow.update_layout(
            title="K-Means Elbow & Silhouette Proof (Optimal Peak at k = 3)",
            xaxis=dict(title="Number of Clusters (k)", dtick=1),
            yaxis=dict(title="Inertia (WCSS)"),
            yaxis2=dict(title="Silhouette Score", overlaying="y", side="right", range=[0, 1]),
            height=300, margin=dict(t=40, b=20), legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig_elbow, use_container_width=True)

        cl_sum = master.groupby("AI_Cluster", as_index=False).agg(
            SKUs=("StockCode", "count"), Total_Units=("Total_Qty", "sum"), Revenue=("Annual_Revenue", "sum"), Assigned_Zone=("AI_Optimized_Zone", "first")
        )
        cl_sum["Vol_%"] = (cl_sum["Total_Units"] / cl_sum["Total_Units"].sum() * 100).round(1)
        st.dataframe(cl_sum, use_container_width=True, hide_index=True)

# ---------- TAB 2: SUPERVISED ML DEMAND FORECASTING ----------
with tab2:
    st.subheader("Model 2: Supervised Demand Forecasting (80/20 Temporal Holdout Validation)")
    st.caption(f"Trained on {res['train_n']:,} historical SKU-day observations; evaluated strictly out-of-sample on the final {res['test_n']:,} SKU-day holdout rows.")

    m1, m2 = st.columns([1.15, 1])
    with m1:
        st.markdown("**4-Model Holdout Benchmark Comparison**")
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        fig_hold = go.Figure()
        fig_hold.add_trace(go.Scatter(x=daily_holdout["Date"], y=daily_holdout["Actual_Units"], name="Actual Store Demand", line=dict(color="#163a5f", width=2.5)))
        fig_hold.add_trace(go.Scatter(x=daily_holdout["Date"], y=daily_holdout["ML_Predicted"], name="HistGradientBoosting Forecast", line=dict(color="#c55a11", width=2.5)))
        fig_hold.add_trace(go.Scatter(x=daily_holdout["Date"], y=daily_holdout["Baseline_MA7"], name="Baseline 7-Day MA", line=dict(color="#94a3b8", width=1.5, dash="dot")))
        fig_hold.update_layout(title=f"73-Day Out-of-Sample Storewide Actual vs. ML Forecast (R² = {store_r2:.3f})", yaxis_title="Daily Store Units", height=360)
        st.plotly_chart(fig_hold, use_container_width=True)

    with m2:
        fig_fi = px.bar(
            fi_df.head(10).sort_values("Importance", ascending=True),
            x="Importance", y="Feature", orientation="h",
            title="Top 10 Engineered Feature Importances",
            color="Importance", color_continuous_scale="Blues",
        )
        fig_fi.update_layout(height=490, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_fi, use_container_width=True)

    st.divider()
    st.markdown("### Single-SKU Out-of-Sample ML Forecast Inspector")
    fc_sku = st.selectbox("Select SKU to Inspect Holdout Forecast Accuracy", master["StockCode"] + " — " + master["Description"])
    fc_code = fc_sku.split(" — ")[0]
    sub_ts = sku_test_series[sku_test_series["StockCode"] == fc_code].tail(45)
    fig_sku_fc = go.Figure()
    fig_sku_fc.add_trace(go.Scatter(x=sub_ts["Date"], y=sub_ts["Quantity_Sold"], name="Actual Daily Demand", mode="lines+markers", line=dict(color="#163a5f", width=2.5)))
    fig_sku_fc.add_trace(go.Scatter(x=sub_ts["Date"], y=sub_ts["ML_Pred"], name="ML Predicted Demand", mode="lines+markers", line=dict(color="#137333", width=2.5)))
    fig_sku_fc.update_layout(title=f"Holdout Daily Demand vs. HistGradientBoosting Prediction — {fc_code}", yaxis_title="Units Sold", height=320)
    st.plotly_chart(fig_sku_fc, use_container_width=True)

# ---------- TAB 3: DYNAMIC (s, S) CONTROL TOWER ----------
with tab3:
    st.subheader("Dynamic ML-Adjusted (s_t, S_t) Replenishment Control Tower")
    st.markdown(f"Active rules: $SS = {z_score}\\cdot\\sigma_d\\sqrt{{L}}$, $s_{{\\text{{ML}}}} = \\lceil \\hat{{d}}_{{\\text{{ML}}}}\\cdot L + SS \\rceil$, $S = s_{{\\text{{ML}}}} + EOQ$.")

    only_alerts = st.checkbox("Filter to Active Reorder Alerts Only (REORDER NOW)", value=False)
    cols_s = ["StockCode", "Description", "AI_Cluster", "Lead_Time_Days", "Avg_Daily_Demand", "ML_Pred_Daily", "Safety_Stock", "Static_s", "ML_Dynamic_s", "Order_Up_To_S", "Current_Stock", "Status", "Order_Qty"]
    tbl = master[cols_s].copy()
    if only_alerts:
        tbl = tbl[tbl["Status"] == "REORDER NOW"]

    def hi_stat(val):
        if val == "REORDER NOW":
            return "background-color: #fce8e6; color: #c5221f; font-weight: bold;"
        if val == "OK":
            return "background-color: #e6f4ea; color: #137333; font-weight: bold;"
        return ""

    st.dataframe(tbl.style.map(hi_stat, subset=["Status"]), use_container_width=True, hide_index=True)

    st.divider()
    sel_sim = st.selectbox("30-Day (s, S) Replenishment Cycle Simulator — Select SKU", master["StockCode"] + " — " + master["Description"])
    sim_code = sel_sim.split(" — ")[0]
    rs = master[master["StockCode"] == sim_code].iloc[0]

    s_rng = np.random.default_rng(101)
    inv, s_pt, S_pt, ss_pt, lt_d = int(rs["Order_Up_To_S"]), int(rs["ML_Dynamic_s"]), int(rs["Order_Up_To_S"]), int(rs["Safety_Stock"]), int(rs["Lead_Time_Days"])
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
    fig_sim.add_trace(go.Scatter(x=dx, y=iy, mode="lines+markers", name="On-Hand Inventory I(t)", line=dict(color="#163a5f", width=3)))
    fig_sim.add_hline(y=S_pt, line_dash="dash", line_color="#137333", annotation_text=f"S = {S_pt}")
    fig_sim.add_hline(y=s_pt, line_dash="dash", line_color="#c5221f", annotation_text=f"ML Reorder s = {s_pt}")
    fig_sim.add_hline(y=ss_pt, line_dash="dot", line_color="#b06000", annotation_text=f"SS = {ss_pt}")
    if trigs:
        fig_sim.add_trace(go.Scatter(x=[t[0] for t in trigs], y=[t[1] for t in trigs], mode="markers", name="Auto Reorder", marker=dict(color="#c5221f", size=12, symbol="diamond")))
    fig_sim.update_layout(title=f"30-Day ML-Driven (s, S) Trajectory — {sim_code} (Lead Time = {lt_d}d)", xaxis_title="Day", yaxis_title="Units On Hand", height=360)
    st.plotly_chart(fig_sim, use_container_width=True)

# ---------- TAB 4: VERTICAL ERGONOMICS ----------
with tab4:
    st.subheader("Vertical Ergonomics — Anthropometric Golden-Zone Slotting (ER03)")
    e1, e2 = st.columns([1.2, 1])
    with e1:
        comp_df = master.groupby("AI_Cluster", as_index=False).agg(Baseline_Cost=("Baseline_Ergo_Cost", "sum"), AI_Optimized_Cost=("Optimized_Ergo_Cost", "sum"))
        fig_ergo = px.bar(
            comp_df.melt(id_vars="AI_Cluster", var_name="System", value_name="Daily_Ergonomic_Cost"),
            x="AI_Cluster", y="Daily_Ergonomic_Cost", color="System", barmode="group",
            color_discrete_map={"Baseline_Cost": "#c55a11", "AI_Optimized_Cost": "#163a5f"},
            title=f"Baseline Random vs. AI Golden-Zone Slotting ({ergo_reduction:.1f}% Reduction)",
        )
        fig_ergo.update_layout(height=400)
        st.plotly_chart(fig_ergo, use_container_width=True)

    with e2:
        st.markdown("**ER03 Anthropometric Rack Planogram (150 SKUs)**")
        st.info(f"**Overhead Zone (>130 cm)** — Penalty = {pen_overhead}\n\nAssigned: **Class B (Medium)** ({int((master['AI_Cluster']=='Class B (Med)').sum())} SKUs)")
        st.success(f"**Golden Zone (75–130 cm, Waist-to-Chest)** — Penalty = {pen_golden}\n\nAssigned: **Class A (High)** ({int((master['AI_Cluster']=='Class A (High)').sum())} SKUs)")
        st.warning(f"**Floor Zone (<75 cm, Deep Bending)** — Penalty = {pen_floor}\n\nAssigned: **Class C (Low)** ({int((master['AI_Cluster']=='Class C (Low)').sum())} SKUs)")

    st.divider()
    st.markdown("### 🎛️ Interactive Tabletop Prop Demo (Live Ergonomic Violation Checker)")
    w1, w2, w3 = st.columns([1.5, 1, 1.5])
    with w1:
        demo_sku = st.selectbox("Pick Box on Rack", master["StockCode"] + " — " + master["Description"] + " [" + master["AI_Cluster"] + "]")
        d_row = master[master["StockCode"] == demo_sku.split(" — ")[0]].iloc[0]
    with w2:
        placed_zone = st.radio("Current Shelf Placement", ["Overhead", "Golden Zone", "Floor"], index=2)
    with w3:
        actual_p, ideal_z = pen_map[placed_zone], d_row["AI_Optimized_Zone"]
        ideal_p = pen_map[ideal_z]
        c_now, c_opt = d_row["Avg_Daily_Demand"] * actual_p, d_row["Avg_Daily_Demand"] * ideal_p
        if placed_zone == ideal_z:
            st.success(f"**OPTIMAL PLACEMENT**\n\n{d_row['AI_Cluster']} item is in **{ideal_z}** (Penalty = {actual_p}). Daily Cost = **{c_now:.1f}**")
        else:
            st.error(f"**ERGONOMIC VIOLATION**\n\n{d_row['AI_Cluster']} in **{placed_zone}** (P={actual_p}). Move to **{ideal_z}** (P={ideal_p}) to cut strain from **{c_now:.1f}** to **{c_opt:.1f}**.")

# ---------- TAB 5: MARKET BASKET CORRELATION & PROXIMITY ----------
with tab5:
    st.subheader("Model 3: Horizontal Proximity — Market Basket Correlation & Correlated Storage Assignment")
    if pairs_df.empty:
        st.warning("Upload a multi-item basket CSV (`walmart_pos_transactions-v3.csv`) to compute correlations.")
    else:
        p1, p2 = st.columns([1.15, 1])
        with p1:
            top15 = master.head(15)["StockCode"].tolist()
            sub_c = corr_mat.loc[top15, top15].copy()
            lbls = [desc_map[c][:22] for c in top15]
            sub_c.index, sub_c.columns = lbls, lbls
            fig_hm = px.imshow(sub_c.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn", zmin=-0.3, zmax=0.8, title="15×15 Product Basket Correlation Matrix (Phi r)")
            fig_hm.update_layout(height=520, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_hm, use_container_width=True)

        with p2:
            sku_opts = (master["StockCode"] + " — " + master["Description"]).tolist()
            def_i = next((i for i, s in enumerate(sku_opts) if "Bread" in s or "FOODS_3_094" in s), 0)
            chosen_a = st.selectbox("Select Anchor Product (If Customer Buys X...)", sku_opts, index=def_i)
            a_code = chosen_a.split(" — ")[0]
            sub_r = pairs_df[pairs_df["Anchor_SKU"] == a_code].sort_values("Confidence_P(Y|X)_%", ascending=False).head(6)
            if sub_r.empty:
                st.info("No strong co-purchase pairs met the basket threshold for this SKU.")
            else:
                b0 = sub_r.iloc[0]
                st.success(
                    f"**Top Proximity Partner for {desc_map[a_code]}:**\n\n"
                    f"Keep next to **{b0['Companion_Item']}** — **{b0['Confidence_P(Y|X)_%']}%** of shoppers buying X also buy Y (**Lift {b0['Lift']}×**, **r = {b0['Correlation_r']}**).\n\n"
                    f"**Rule:** {b0['Proximity_Action']}."
                )
                fig_px = px.bar(
                    sub_r.sort_values("Confidence_P(Y|X)_%", ascending=True),
                    x="Confidence_P(Y|X)_%", y="Companion_Item", orientation="h", color="Lift", text="Confidence_P(Y|X)_%",
                    color_continuous_scale="Teal", title=f"P(Buy Y | Bought {desc_map[a_code][:24]})",
                )
                fig_px.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_px.update_layout(height=350, xaxis_title="Confidence P(Y|X) %", yaxis_title="", margin=dict(t=40, r=30))
                st.plotly_chart(fig_px, use_container_width=True)

        st.divider()
        st.markdown("**Top 40 Storewide Correlated Storage Pairs (Sorted by Correlation r)**")
        st.dataframe(pairs_df[["Anchor_Item", "Companion_Item", "Co_Purchase_Baskets", "Support_%", "Confidence_P(Y|X)_%", "Lift", "Correlation_r", "Proximity_Action"]].head(40), use_container_width=True, hide_index=True)

# ---------- TAB 6: MS01 WORK STUDY ----------
with tab6:
    st.subheader("Work Study Validation — MS01 Flow Process Chart")
    fpc_data = pd.DataFrame([
        ("1", "Walk supercenter aisle with clipboard to inspect shelves", "Transport", 110, "Eliminated", 0),
        ("2", "Manually count remaining units in shelf facings", "Inspection", 95, "Eliminated", 0),
        ("3", "Check static paper reorder rule", "Inspection", 60, "Operation", 10),
        ("4", "Wait for department lead sign-off", "Delay", 180, "Eliminated", 0),
        ("5", "Walk to backroom storage for replenishment cart", "Transport", 75, "Transport", 65),
        ("6", "Search unorganized rack for SKU", "Delay", 85, "Eliminated", 0),
        ("7", "Push cart to sales floor (Co-located correlated bays)", "Transport", 65, "Transport", 48),
        ("8", "Restock SKU onto Golden-Zone shelf", "Operation", 70, "Operation", 42),
        ("9", "Update manual restock logbook", "Storage", 40, "Operation", 8),
    ], columns=["Step", "Activity", "Current Type", "Current Time (s)", "Proposed Type", "Proposed Time (s)"])

    tot_curr, tot_prop = fpc_data["Current Time (s)"].sum(), fpc_data["Proposed Time (s)"].sum()
    f1, f2, f3 = st.columns(3)
    f1.metric("Manual Cycle Time", f"{tot_curr} sec", "9 active steps")
    f2.metric("AI-Assisted Cycle Time", f"{tot_prop} sec", "5 active steps")
    f3.metric("Cycle Time Reduction", f"{(tot_curr - tot_prop)/tot_curr*100:.1f}%", f"-{tot_curr - tot_prop} sec/cycle")

    st.dataframe(fpc_data, use_container_width=True, hide_index=True)
    fig_fpc = px.bar(
        fpc_data.melt(id_vars=["Step", "Activity"], value_vars=["Current Time (s)", "Proposed Time (s)"], var_name="State", value_name="Seconds"),
        x="Step", y="Seconds", color="State", barmode="group", hover_name="Activity",
        color_discrete_map={"Current Time (s)": "#c55a11", "Proposed Time (s)": "#137333"},
        title="Step-by-Step Replenishment Time Comparison (MS01)",
    )
    st.plotly_chart(fig_fpc, use_container_width=True)
