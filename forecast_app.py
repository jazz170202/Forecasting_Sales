# app.py

import streamlit as st
import pandas as pd
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

st.set_page_config(page_title="Sales Forecast App", layout="wide")

st.title("📊 Monthly Sales Forecasting App")

# Load CSV (single file, no upload)
df = pd.read_csv(r"C:\Data_Analysis\Forecasting_Sales\train.csv")

st.subheader("Raw Data Preview")
st.dataframe(df.head())

# Convert Order Date column
df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce",
    dayfirst=True
)

# Remove invalid dates
df = df.dropna(subset=["Order Date"])

# =============================
# Aggregate monthly sales
# =============================

monthly_sales = (
    df
    .groupby(df["Order Date"].dt.to_period("M"))["Sales"]
    .sum()
    .reset_index()
)

monthly_sales["Order Date"] = monthly_sales["Order Date"].dt.to_timestamp()

monthly_sales = monthly_sales.sort_values("Order Date").reset_index(drop=True)

# =============================
# Sales Summary
# =============================

st.subheader("📊 Sales Summary")

total_sales = monthly_sales["Sales"].sum()
avg_sales = monthly_sales["Sales"].mean()
max_sales = monthly_sales["Sales"].max()
min_sales = monthly_sales["Sales"].min()

best_month = monthly_sales.loc[
    monthly_sales["Sales"].idxmax(), "Order Date"
]

worst_month = monthly_sales.loc[
    monthly_sales["Sales"].idxmin(), "Order Date"
]

st.write(f"💰 Total Sales: {total_sales:,.2f}")
st.write(f"📅 Average Monthly Sales: {avg_sales:,.2f}")
st.write(f"🏆 Best Month: {best_month.strftime('%B %Y')} ({max_sales:,.2f})")
st.write(f"📉 Worst Month: {worst_month.strftime('%B %Y')} ({min_sales:,.2f})")

# =============================
# Monthly Chart
# =============================

st.subheader("📈 Monthly Sales Trend")

st.line_chart(
    monthly_sales.set_index("Order Date")["Sales"]
)

# =============================
# Feature Engineering (FIXED)
# =============================

# Trend
monthly_sales["t"] = np.arange(len(monthly_sales))

# Calendar features
monthly_sales["month"] = monthly_sales["Order Date"].dt.month
monthly_sales["quarter"] = monthly_sales["Order Date"].dt.quarter

# Lag features
monthly_sales["lag_1"] = monthly_sales["Sales"].shift(1)
monthly_sales["lag_3"] = monthly_sales["Sales"].shift(3)
monthly_sales["lag_6"] = monthly_sales["Sales"].shift(6)
monthly_sales["lag_12"] = monthly_sales["Sales"].shift(12)

# Rolling features (NO leakage)
monthly_sales["rolling_3"] = (
    monthly_sales["Sales"].shift(1).rolling(3).mean()
)

monthly_sales["rolling_6"] = (
    monthly_sales["Sales"].shift(1).rolling(6).mean()
)

# Drop missing
monthly_sales = monthly_sales.dropna().reset_index(drop=True)

# =============================
# Train / Test Split
# =============================

train = monthly_sales[:-6]
test = monthly_sales[-6:]

features = [
    "t",
    "month",
    "quarter",
    "lag_1",
    "lag_3",
    "lag_6",
    "rolling_3",
    "rolling_6"
]

X_train = train[features]
y_train = train["Sales"]

X_test = test[features]
y_test = test["Sales"]

# =============================
# Model Training
# =============================

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42
)

model.fit(X_train, y_train)

# =============================
# Evaluation
# =============================

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

st.subheader("📌 Model Performance (Last 6 Months)")

col1, col2 = st.columns(2)

col1.metric("MAE", f"{mae:,.2f}")
col2.metric("RMSE", f"{rmse:,.2f}")

# =============================
# Actual vs Forecast Plot
# =============================

st.subheader("📉 Actual vs Forecast")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    monthly_sales["Order Date"],
    monthly_sales["Sales"],
    label="Actual"
)

ax.plot(
    test["Order Date"],
    y_pred,
    label="Forecast",
    marker="o"
)

ax.set_xlabel("Month")
ax.set_ylabel("Sales")
ax.legend()

st.pyplot(fig)

# =============================
# Next Month Prediction
# =============================

st.subheader("🔮 Next Month Forecast")

last = monthly_sales.iloc[-1]

future_date = last["Order Date"] + pd.DateOffset(months=1)

future = pd.DataFrame([{
    "t": last["t"] + 1,
    "month": future_date.month,
    "quarter": future_date.quarter,
    "lag_1": last["Sales"],
    "lag_3": monthly_sales.iloc[-3]["Sales"],
    "lag_6": monthly_sales.iloc[-6]["Sales"],
    "rolling_3": monthly_sales["Sales"].tail(3).mean(),
    "rolling_6": monthly_sales["Sales"].tail(6).mean()
}])

next_forecast = model.predict(future)[0]

st.success(
    f"📈 Predicted Sales for {future_date.strftime('%B %Y')}: {next_forecast:,.2f}"
)

# =============================
# Inventory Risk Check
# =============================
st.subheader("🚨 Inventory Risk Check")

# Example inventory inputs (could be dynamic / from CSV)
current_stock = st.number_input("Current Stock (units)", value=500)
lead_time_days = st.number_input("Supplier Lead Time (days)", value=7)
safety_buffer_days = st.number_input("Safety Buffer (days)", value=3)
overstock_multiplier = st.number_input("Overstock Factor", value=3.0)

# Calculate average daily forecast
forecasted_sales = next_forecast
avg_daily_forecast = forecasted_sales / 30  # approx per day

# Stockout logic
days_of_stock_left = current_stock / avg_daily_forecast
required_days = lead_time_days + safety_buffer_days

if days_of_stock_left < required_days:
    st.warning(f"⚠️ Stockout Risk! Only {days_of_stock_left:.1f} days of stock left.")
else:
    st.success(f"✅ Stock is sufficient for {days_of_stock_left:.1f} days.")

# Overstock logic
if current_stock > forecasted_sales * overstock_multiplier:
    st.warning(f"⚠️ Overstock Risk! Current stock is {current_stock}, forecasted demand is {forecasted_sales:.0f}.")
else:
    st.info(f"Stock levels are within safe range.")

