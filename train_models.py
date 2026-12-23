"""
Walmart Store CA_1 — End-to-End ML Training & Evaluation Pipeline
IM233AI Work Systems Design PBL

Trains and evaluates 3 integrated AI/Analytics models on walmart_pos_transactions-v3.csv:
  1. Unsupervised K-Means Clustering (Velocity ABC Segmentation + Elbow/Silhouette Proof)
  2. Supervised Demand Forecasting (7-Day MA vs. Ridge vs. Random Forest vs. HistGradientBoosting)
  3. Market Basket Correlation & Correlated Storage Assignment (Support, Confidence, Lift, Phi r)

Usage:
  python train_models.py
"""

import time
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor


def main(csv_path="walmart_pos_transactions-v3.csv", save_artifacts=True):
    t0 = time.time()
    print("=" * 78)
    print("WALMART STORE CA_1 — AI INVENTORY REPLENISHMENT MODEL TRAINING PIPELINE")
    print("=" * 78)

    # 1. Load & ETL Clean
    raw_df = pd.read_csv(csv_path)
    clean_df = raw_df[(~raw_df["InvoiceNo"].astype(str).str.startswith("C")) & (raw_df["Quantity"] > 0)].copy()
    clean_df["Date"] = pd.to_datetime(clean_df["InvoiceDate"]).dt.date
    clean_df["Revenue"] = clean_df["Quantity"] * clean_df["UnitPrice"]
    print(f"[ETL] Raw rows: {len(raw_df):,} | Clean rows: {len(clean_df):,} | Voids removed: {len(raw_df) - len(clean_df):,}")

    # Build complete 365-day × SKU panel
    all_dates = pd.date_range(clean_df["Date"].min(), clean_df["Date"].max(), freq="D").date
    sku_meta = (
        clean_df.groupby("StockCode", as_index=False)
        .agg(Dept_ID=("Dept_ID", "first"), Category=("Category", "first"), Description=("Description", "first"), UnitPrice=("UnitPrice", "median"))
    )
    daily_agg = clean_df.groupby(["Date", "StockCode"], as_index=False).agg(Quantity_Sold=("Quantity", "sum"), Revenue=("Revenue", "sum"))
    full_grid = pd.MultiIndex.from_product([all_dates, sku_meta["StockCode"]], names=["Date", "StockCode"]).to_frame(index=False)
    full_daily = full_grid.merge(daily_agg, on=["Date", "StockCode"], how="left").fillna(0)
    full_daily = full_daily.merge(sku_meta[["StockCode", "Category", "UnitPrice"]], on="StockCode", how="left")
    full_daily = full_daily.sort_values(["StockCode", "Date"]).reset_index(drop=True)

    sku_stats = (
        full_daily.groupby("StockCode", as_index=False)
        .agg(
            Total_Qty_365D=("Quantity_Sold", "sum"),
            Annual_Revenue=("Revenue", "sum"),
            Order_Frequency_Days=("Quantity_Sold", lambda x: int((x > 0).sum())),
            Avg_Daily_Demand=("Quantity_Sold", "mean"),
            Daily_Demand_StdDev=("Quantity_Sold", "std"),
        )
    )
    master = sku_meta.merge(sku_stats, on="StockCode")

    # 2. Model 1 — Unsupervised K-Means Clustering + Elbow Validation
    print("\n--- MODEL 1: UNSUPERVISED K-MEANS VELOCITY CLUSTERING ---")
    scaler = StandardScaler()
    X_cluster = scaler.fit_transform(master[["Total_Qty_365D", "Order_Frequency_Days", "Daily_Demand_StdDev"]])
    for k in range(2, 7):
        km_k = KMeans(n_clusters=k, random_state=42, n_init="auto")
        lbls = km_k.fit_predict(X_cluster)
        print(f"  k={k} | Inertia (WCSS) = {km_k.inertia_:7.2f} | Silhouette Score = {silhouette_score(X_cluster, lbls):.4f}")

    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
    master["_c"] = kmeans.fit_predict(X_cluster)
    order = master.groupby("_c")["Total_Qty_365D"].mean().sort_values(ascending=False).index.tolist()
    label_map = {order[0]: "Class A", order[1]: "Class B", order[2]: "Class C"}
    master["AI_KMeans_Class"] = master["_c"].map(label_map)
    master.drop(columns=["_c"], inplace=True)
    print("  Selected k=3 Cluster Distribution:", master["AI_KMeans_Class"].value_counts().to_dict())

    # 3. Model 2 — Supervised Demand Forecasting (80/20 Temporal Holdout)
    print("\n--- MODEL 2: SUPERVISED DEMAND FORECASTING (80/20 TEMPORAL SPLIT) ---")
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
    cutoff = fd_ml["Date_dt"].max() - pd.Timedelta(days=72)
    train_df = fd_ml[fd_ml["Date_dt"] < cutoff].copy()
    test_df = fd_ml[fd_ml["Date_dt"] >= cutoff].copy()

    feat_cols = [
        "dow", "month", "is_weekend", "is_payday", "is_holiday_season", "cat_code", "UnitPrice",
        "lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_mean_14", "roll_mean_28", "roll_std_14"
    ]
    X_train, y_train = train_df[feat_cols], train_df["Quantity_Sold"]
    X_test, y_test = test_df[feat_cols], test_df["Quantity_Sold"]
    print(f"  Train samples: {len(train_df):,} | Holdout Test samples: {len(test_df):,} (73 days)")

    models = {
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(n_estimators=70, max_depth=11, min_samples_leaf=8, random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=140, max_depth=6, learning_rate=0.05, min_samples_leaf=20, random_state=42),
    }

    # Baseline MA7
    ma7_pred = test_df["roll_mean_7"].values
    print(f"  Baseline (7-Day MA)    | MAE: {mean_absolute_error(y_test, ma7_pred):.3f} | RMSE: {root_mean_squared_error(y_test, ma7_pred):.3f} | R2: {r2_score(y_test, ma7_pred):.4f}")

    fitted = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        y_hat = np.clip(mdl.predict(X_test), 0, None)
        fitted[name] = mdl
        print(f"  {name:<22} | MAE: {mean_absolute_error(y_test, y_hat):.3f} | RMSE: {root_mean_squared_error(y_test, y_hat):.3f} | R2: {r2_score(y_test, y_hat):.4f}")

    test_df["ML_Pred"] = np.clip(fitted["HistGradientBoosting"].predict(X_test), 0, None)
    agg_test = test_df.groupby("Date", as_index=False).agg(Actual=("Quantity_Sold", "sum"), Pred=("ML_Pred", "sum"))
    store_r2 = r2_score(agg_test["Actual"], agg_test["Pred"])
    store_mape = (np.abs(agg_test["Actual"] - agg_test["Pred"]) / agg_test["Actual"]).mean() * 100
    print(f"  >> Champion Storewide Daily Aggregate R2 = {store_r2:.4f} | Daily MAPE = {store_mape:.2f}%")

    # 4. Model 3 — Market Basket Correlation & Affinity
    print("\n--- MODEL 3: MARKET BASKET CORRELATION & PROXIMITY ASSIGNMENT ---")
    basket_mat = clean_df.assign(p=1).pivot_table(index="InvoiceNo", columns="StockCode", values="p", aggfunc="max", fill_value=0)
    corr_mat = basket_mat.corr().fillna(0)
    co_occur = basket_mat.T.dot(basket_mat)
    item_counts = basket_mat.sum(axis=0)
    desc_map = dict(zip(master["StockCode"], master["Description"]))

    bread_code = "FOODS_3_094"
    if bread_code in basket_mat.columns:
        print(f"  Checkout Baskets Analyzed: {len(basket_mat):,} | Avg Basket Size: {basket_mat.sum(axis=1).mean():.2f} SKUs")
        print("  Top 3 Proximity Companions for Wonder Classic White Bread (FOODS_3_094):")
        bread_corr = corr_mat[bread_code].drop(bread_code).sort_values(ascending=False).head(3)
        for comp_code, r_val in bread_corr.items():
            conf = co_occur.loc[bread_code, comp_code] / item_counts[bread_code]
            lift = conf / (item_counts[comp_code] / len(basket_mat))
            print(f"    -> {desc_map[comp_code]:<40} | Conf: {conf*100:5.1f}% | Lift: {lift:.2f}x | r = {r_val:.3f}")

    if save_artifacts:
        artifact = {
            "scaler": scaler,
            "kmeans": kmeans,
            "kmeans_label_map": label_map,
            "champion_forecaster": fitted["HistGradientBoosting"],
            "feature_cols": feat_cols,
        }
        joblib.dump(artifact, "walmart_trained_models.joblib")
        print("\n[SAVED] Trained model bundle written to: walmart_trained_models.joblib")

    print(f"\nPipeline completed in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
