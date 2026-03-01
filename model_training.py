import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# Load dataset
data = pd.read_csv("data/final_forest_dataset.csv")

X = data[["Forest_Area",
          "CO2_Emissions",
          "Agricultural_Land",
          "Population_Density"]]

y = data["Biomass"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf_model = RandomForestRegressor(random_state=42)
xgb_model = XGBRegressor(random_state=42)

models = {
    "Random Forest": rf_model,
    "XGBoost": xgb_model
}

print("\n===== MODEL COMPARISON =====")

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print(f"\n{name}")
    print("MAE:", mean_absolute_error(y_test, preds))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, preds)))
    print("R2:", r2_score(y_test, preds))
    print("CrossVal R2:",
          cross_val_score(model, X, y, cv=5, scoring="r2").mean())

# Final XGBoost model
final_model = XGBRegressor(random_state=42)
final_model.fit(X_train, y_train)

joblib.dump(final_model, "biomass_model.pkl")

# SHAP
# SHAP Explainer
explainer = shap.TreeExplainer(final_model)
joblib.dump(explainer, "shap_explainer.pkl")

print("Model and SHAP Explainer saved successfully!")
print("Training Complete 🚀")