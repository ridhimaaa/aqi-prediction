import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ── Load Data ──────────────────────────────
df = pd.read_csv('data/city_day.csv')

# ── Preprocessing ──────────────────────────────
df = df.drop(columns=['AQI_Bucket', 'Xylene'])
df = df.dropna(subset=['AQI'])

cols = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene']
for col in cols:
    df[col] = df[col].fillna(df[col].median())

print("Shape after cleaning:", df.shape)

# ── Features and Target ──────────────────────────────
X = df[cols]
y = df['AQI']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training size: {X_train.shape} | Testing size: {X_test.shape}")

# ── Model 1: Linear Regression ──────────────────────────────
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_r2   = r2_score(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_mae  = mean_absolute_error(y_test, lr_pred)

print("\n── Linear Regression ──────────────────")
print(f"  R2   : {lr_r2:.4f}")
print(f"  RMSE : {lr_rmse:.2f}")
print(f"  MAE  : {lr_mae:.2f}")

# ── Model 2: Random Forest ──────────────────────────────
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_r2   = r2_score(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_mae  = mean_absolute_error(y_test, rf_pred)

print("\n── Random Forest ──────────────────────")
print(f"  R2   : {rf_r2:.4f}")
print(f"  RMSE : {rf_rmse:.2f}")
print(f"  MAE  : {rf_mae:.2f}")

# ── Model 3: XGBoost ──────────────────────────────
xgb = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_r2   = r2_score(y_test, xgb_pred)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
xgb_mae  = mean_absolute_error(y_test, xgb_pred)

print("\n── XGBoost ────────────────────────────")
print(f"  R2   : {xgb_r2:.4f}")
print(f"  RMSE : {xgb_rmse:.2f}")
print(f"  MAE  : {xgb_mae:.2f}")

# ── Model Comparison Table ──────────────────────────────
print("\n── Model Comparison ───────────────────────────────")
print(f"{'Model':<22} {'R2':>8} {'RMSE':>8} {'MAE':>8}")
print("-" * 50)
print(f"{'Linear Regression':<22} {lr_r2:>8.4f} {lr_rmse:>8.2f} {lr_mae:>8.2f}")
print(f"{'Random Forest':<22} {rf_r2:>8.4f} {rf_rmse:>8.2f} {rf_mae:>8.2f}")
print(f"{'XGBoost':<22} {xgb_r2:>8.4f} {xgb_rmse:>8.2f} {xgb_mae:>8.2f}")

best_model = max([('Linear Regression', lr_r2), ('Random Forest', rf_r2), ('XGBoost', xgb_r2)], key=lambda x: x[1])
print(f"\nBest Model: {best_model[0]} with R2 = {best_model[1]:.4f}")

# ── Feature Importance ──────────────────────────────
feat_importance = pd.Series(rf.feature_importances_, index=cols)
feat_importance = feat_importance.sort_values(ascending=False)

print("\n── Feature Importance (Random Forest) ─────────────")
for feat, score in feat_importance.items():
    print(f"  {feat:<12} : {score:.4f}")

plt.figure(figsize=(10,6))
feat_importance.plot(kind='bar', color='steelblue')
plt.title('Feature Importance - Random Forest')
plt.ylabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png')


# ── WAQI Live API ──────────────────────────────
WAQI_TOKEN = "16bbc60dcc5e0ab98b22ea4c70bf53dc45c3e6be"

def get_live_aqi(city):
    url = f"https://api.waqi.info/feed/{city}/?token={WAQI_TOKEN}"
    response = requests.get(url)
    data = response.json()
    if data['status'] == 'ok':
        aqi = data['data']['aqi']
        dominant = data['data']['dominentpol']
        return aqi, dominant
    else:
        return None, None

def health_advisory(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 200:
        return "Unhealthy"
    elif aqi <= 300:
        return "Very Unhealthy"
    else:
        return "Hazardous"

cities = ['mumbai', 'delhi', 'pune', 'bangalore', 'hyderabad']

print("\n── Live AQI Data ──────────────────────────────────")
print(f"{'City':<15} {'Live AQI':>10} {'Dominant Pol':>15} {'Status':>15}")
print("-" * 60)

for city in cities:
    aqi, dominant = get_live_aqi(city)
    if aqi:
        status = health_advisory(aqi)
        print(f"{city.capitalize():<15} {aqi:>10} {dominant:>15} {status:>15}")
    else:
        print(f"{city.capitalize():<15} {'unavailable':>10}")