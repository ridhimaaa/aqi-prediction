# 🌫️ Air Quality Index (AQI) Prediction System

A machine learning project that predicts Air Quality Index (AQI) for Indian cities using real-world pollution data, with live AQI fetching via the WAQI API.

---

## 📌 Project Overview

This project compares multiple ML regression models to predict AQI based on pollutant levels including PM2.5, PM10, NO2, CO, SO2, and Ozone. It also integrates a live API to fetch real-time AQI data for major Indian cities.

---

## 📊 Dataset

- **Source:** [Air Quality Data in India (2015-2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india)
- **Records:** 29,531 rows across 26 Indian cities
- **Features:** PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene
- **Target:** AQI (Air Quality Index)

---

## ⚙️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- WAQI API

---

## 🤖 Models Trained

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.8070 | 59.44 | 31.17 |
| Random Forest | 0.9086 | 40.91 | 20.94 |
| XGBoost | 0.8999 | 42.81 | 21.32 |

✅ **Best Model: Random Forest with R² = 0.91**

---

## 🔍 Feature Importance

PM2.5 and CO are the dominant predictors contributing 87% of the model's decision making — consistent with real world research on Indian urban air pollution.

![Feature Importance](feature_importance.png)

---

## 🌐 Live AQI Integration

Live AQI data fetched from [WAQI API](https://aqicn.org) for 5 major Indian cities:

| City | Live AQI | Dominant Pollutant | Status |
|---|---|---|---|
| Mumbai | 140 | PM2.5 | Unhealthy |
| Delhi | 108 | PM10 | Unhealthy |
| Pune | 232 | PM2.5 | Very Unhealthy |
| Bangalore | 60 | PM2.5 | Moderate |
| Hyderabad | 72 | PM2.5 | Moderate |

---

## 🚀 How to Run

1. Clone the repo:
git clone https://github.com/ridhimaaa/aqi-prediction.git

2. Install dependencies:
pip install pandas numpy scikit-learn xgboost matplotlib requests

3. Add your WAQI API token in `ai.py`:
```python
WAQI_TOKEN = "your_token_here"
```

4. Run the project:
python ai.py

---

## 📈 Key Insights

- PM2.5 contributes 49% to AQI prediction — highest among all pollutants
- CO contributes 37% — indicating vehicular emissions are a major factor
- Random Forest outperforms Linear Regression by 10% — confirming non-linear relationships in pollution data
- Pune had the highest live AQI (232) among cities tested — Very Unhealthy category

---

## 👩‍💻 Author

**Ridhimaa Malandkar**  
Final Year B.Tech — Electronics and Communication  
Usha Mittal Institute of Technology, Mumbai  
[LinkedIn](https://www.linkedin.com/in/ridhimaa-malandkar/) | [GitHub](https://github.com/ridhimaaa)