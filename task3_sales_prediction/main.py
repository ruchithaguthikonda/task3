from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "task3_sales_prediction"
OUT.mkdir(parents=True, exist_ok=True)
DATA_PATH = ROOT / "outputs" / "sales_marketing_synthetic.csv"

def create_synthetic_data(n=600, seed=42):
    """Create transparent demo data; it is not collected from a real company."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=36, freq="MS")
    date = rng.choice(dates, size=n)
    platform = rng.choice(["Instagram", "Google", "YouTube", "Facebook"], size=n)
    segment = rng.choice(["Students", "Professionals", "Families"], size=n)
    ad_spend = rng.uniform(5000, 100000, size=n)
    platform_effect = pd.Series(platform).map({
        "Instagram": 1.08, "Google": 1.25, "YouTube": 1.12, "Facebook": 0.95
    }).to_numpy()
    segment_effect = pd.Series(segment).map({
        "Students": 0.92, "Professionals": 1.18, "Families": 1.05
    }).to_numpy()
    seasonal = 1 + 0.12 * np.sin(2 * np.pi * (pd.DatetimeIndex(date).month.to_numpy() / 12))
    noise = rng.normal(0, 4500, size=n)
    sales = np.maximum(1000, 0.72 * ad_spend * platform_effect *
                       segment_effect * seasonal + 12000 + noise)
    df = pd.DataFrame({
        "date": date,
        "advertising_spend": ad_spend.round(2),
        "target_segment": segment,
        "platform": platform,
        "sales": sales.round(2),
    })
    return df

def main():
    df = create_synthetic_data()
    df.to_csv(DATA_PATH, index=False)
    print("SALES DATASET (synthetic demonstration data)")
    print(df.head())
    print("Rows:", len(df), "| Missing values:", int(df.isna().sum().sum()))

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year

    features = ["advertising_spend", "target_segment", "platform", "month", "quarter", "year"]
    X, y = df[features], df["sales"]
    numeric = ["advertising_spend", "month", "quarter", "year"]
    categorical = ["target_segment", "platform"]
    pre = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = Pipeline([
        ("preprocess", pre),
        ("regressor", RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1
        )),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.20, random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)

    metrics = {
        "data_type": "synthetic demonstration data – not real company data",
        "records": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "MAE": float(mae), "RMSE": rmse, "R2": float(r2),
        "target": "sales",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(model, OUT / "sales_random_forest.joblib")
    pd.DataFrame({"actual_sales": y_test, "predicted_sales": pred}).to_csv(
        OUT / "test_predictions.csv", index=False
    )

    platform_sales = df.groupby("platform", as_index=False)["sales"].mean()
    plt.figure(figsize=(8, 5))
    sns.barplot(data=platform_sales, x="platform", y="sales", color="steelblue")
    plt.title("Average Sales by Advertising Platform")
    plt.xlabel("Platform")
    plt.ylabel("Average sales (synthetic units)")
    plt.tight_layout()
    plt.savefig(OUT / "sales_by_platform.png", dpi=160)
    plt.close()

    segment_sales = df.groupby("target_segment", as_index=False)["sales"].mean()
    plt.figure(figsize=(8, 5))
    sns.barplot(data=segment_sales, x="target_segment", y="sales", color="steelblue")
    plt.title("Average Sales by Customer Segment")
    plt.xlabel("Target segment")
    plt.ylabel("Average sales (synthetic units)")
    plt.tight_layout()
    plt.savefig(OUT / "sales_by_segment.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 6))
    sns.scatterplot(x=y_test, y=pred, alpha=.65)
    low, high = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
    plt.plot([low, high], [low, high], "r--")
    plt.title("Sales Prediction – Actual vs Predicted")
    plt.xlabel("Actual sales")
    plt.ylabel("Predicted sales")
    plt.tight_layout()
    plt.savefig(OUT / "actual_vs_predicted.png", dpi=160)
    plt.close()

    print(f"MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | R2: {r2:.3f}")
    print("Synthetic data, model, metrics and charts saved to:", OUT)

if __name__ == "__main__":
    main()
