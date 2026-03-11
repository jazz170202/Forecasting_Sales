# 📊 Sales Forecasting & Inventory Risk Prediction

A machine learning application that forecasts **monthly sales** and detects **inventory risks** such as stockouts and overstocking.

The project combines **time-series feature engineering, XGBoost regression, and an interactive Streamlit dashboard** to simulate a real-world business analytics tool.

---

# 🚀 Project Overview

Demand forecasting is essential for retail and supply chain operations. Poor forecasting can lead to:

- ❌ **Stockouts** – lost sales due to insufficient inventory  
- ❌ **Overstocking** – increased storage costs and tied-up capital  

This project predicts future sales using machine learning and translates forecasts into **inventory risk alerts**, helping businesses make **data-driven inventory decisions**.

---

# 🛠 Technologies Used

- Python  
- Pandas  
- NumPy  
- XGBoost  
- Scikit-learn  
- Matplotlib  
- Streamlit  

---

# 📈 Key Features

### 📊 Sales Trend Analysis

- Aggregates transactional data into **monthly sales**
- Displays historical trends using interactive charts

### 🔧 Time-Series Feature Engineering

The model learns temporal patterns using:

- Lag features (1, 3, 6 months)
- Rolling averages
- Calendar features (month, quarter)
- Trend variable

### 🤖 Machine Learning Forecasting

Sales predictions are generated using an **XGBoost regression model**, a powerful gradient boosting algorithm commonly used for structured data.

Model configuration includes:

- 200 estimators  
- learning rate: 0.05  
- max depth: 3  

---

# 📉 Model Evaluation

The model is evaluated on the **last 6 months of data**.

Evaluation metrics:

- **MAE (Mean Absolute Error)** – average prediction error  
- **RMSE (Root Mean Squared Error)** – penalizes large forecasting errors  

These metrics help assess the reliability of the predictions.

---

# 🔮 Next Month Sales Prediction

The model generates a **forecast for the upcoming month** based on recent sales trends and lagged features.

This forecast serves as the input for the **inventory risk analysis module**.

---

# 🚨 Inventory Risk Detection

The dashboard includes an operational decision-support component.

Users can input:

- Current stock level  
- Supplier lead time  
- Safety buffer  
- Overstock threshold  

The system then calculates:

### ⚠ Stockout Risk

Triggers when available inventory cannot cover forecasted demand until the next restock.

### ⚠ Overstock Risk

Triggers when inventory significantly exceeds predicted demand.

---

# 🖥 Interactive Dashboard

The application is built with **Streamlit**, providing an interactive interface where users can:

- Explore historical sales trends  
- View model performance  
- Generate future sales forecasts  
- Evaluate inventory risks dynamically  

---

# ▶ Running the Project

### 1️⃣ Clone the repository

```bash
git clone https://github.com/yourusername/sales-forecasting-app.git
cd sales-forecasting-app
```

### 2️⃣ Install dependencies
pip install -r requirements.txt

### 3️⃣ Run the Streamlit app
streamlit run app.py
