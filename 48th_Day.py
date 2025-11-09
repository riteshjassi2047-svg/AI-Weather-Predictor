# Day 48 — Smart Auto Model Selector
# 🎯 Goal: Automatically choose the best ML model and predict Goal using user input

import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# -------------------- PAGE SETUP --------------------
st.set_page_config(page_title="Day 48 - Smart AI Predictor", page_icon="🌦️", layout="centered")

st.title("🌦️ Smart AI Weather Goal Predictor (Day 48)")
st.write("### 🤖 Automatically selects the best ML model for accurate predictions!")

# -------------------- LOAD DATA --------------------
data = pd.read_csv("weather.csv")

X = data[['Temperature', 'Humidity', 'Rainfall']]
y = data['Goal']

# -------------------- TRAIN MULTIPLE MODELS --------------------
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X, y)
    y_pred = model.predict(X)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    results[name] = {"Model": model, "MAE": mae, "R²": r2}

# -------------------- FIND BEST MODEL --------------------
best_model_name = max(results, key=lambda x: results[x]["R²"])
best_model = results[best_model_name]["Model"]

st.success(f"🏆 Best Model: **{best_model_name}** with R² = {results[best_model_name]['R²']:.3f}")

# -------------------- USER INPUT --------------------
st.write("### 🌡️ Enter Current Weather Data")

temp = st.slider("Temperature (°C)", 20, 40, 30)
humidity = st.slider("Humidity (%)", 30, 80, 60)
rainfall = st.slider("Rainfall (mm)", 0, 10, 2)

input_data = pd.DataFrame([[temp, humidity, rainfall]], columns=['Temperature', 'Humidity', 'Rainfall'])

# -------------------- PREDICT GOAL --------------------
if st.button("🔮 Predict Goal"):
    predicted_goal = best_model.predict(input_data)[0]
    st.success(f"🎯 Predicted Goal: **{predicted_goal:.2f}**")
    st.write(f"✅ Prediction made using **{best_model_name}** model!")

# -------------------- SHOW DATA --------------------
with st.expander("📊 Show Dataset"):
    st.dataframe(data)

# -------------------- INSIGHTS --------------------
st.write("""
### 📘 Insights:
- The app compares Linear Regression, Decision Tree, and Random Forest automatically.
- Whichever model performs best (highest R² score) is chosen for prediction.
- The sliders simulate **real-time weather input** for prediction.

**Next (Day 49):**
👉 Deploy this project to **Streamlit Cloud** or **Hugging Face Spaces** and make it live online! 🌐
""")
