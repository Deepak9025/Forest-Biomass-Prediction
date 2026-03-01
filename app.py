import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# ----------------------------
# Load Model and Explainer
# ----------------------------
model = joblib.load("biomass_model.pkl")
explainer = joblib.load("shap_explainer.pkl")

st.set_page_config(page_title="Forest Biomass Prediction", layout="wide")

st.title("🌍 Forest Biomass Prediction System")
st.write("Predict forest biomass and understand what factors influenced the result.")

# ----------------------------
# Sidebar Inputs
# ----------------------------
st.sidebar.header("Enter Environmental Inputs")

forest_area = st.sidebar.number_input(
    "Forest Area (sq. km)", min_value=0.0, value=50000.0
)

co2 = st.sidebar.number_input(
    "CO2 Emissions (kt)", min_value=0.0, value=100000.0
)

agri = st.sidebar.number_input(
    "Agricultural Land (%)", min_value=0.0, max_value=100.0, value=30.0
)

pop_density = st.sidebar.number_input(
    "Population Density (per sq. km)", min_value=0.0, value=150.0
)

# ----------------------------
# Prediction Button
# ----------------------------
if st.sidebar.button("Predict Biomass"):

    input_data = pd.DataFrame([[
        forest_area,
        co2,
        agri,
        pop_density
    ]], columns=[
        "Forest_Area",
        "CO2_Emissions",
        "Agricultural_Land",
        "Population_Density"
    ])

    # ----------------------------
    # Model Prediction
    # ----------------------------
    prediction = model.predict(input_data)[0]

    st.subheader("🌲 Predicted Forest Biomass")
    st.success(f"{prediction:,.2f}")

    # ----------------------------
    # SHAP Explanation
    # ----------------------------
    shap_values = explainer(input_data)

    st.subheader("📊 Feature Impact Visualization")

    fig, ax = plt.subplots()
    shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(fig)

    # ----------------------------
    # Clean Contribution Table
    # ----------------------------
    feature_names = input_data.columns
    values = shap_values.values[0]

    contribution_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact Value": values
    })

    # Add simple effect column
    def interpret(x):
        if x > 0:
            return "⬆ Increased Biomass"
        else:
            return "⬇ Decreased Biomass"

    contribution_df["Effect"] = contribution_df["Impact Value"].apply(interpret)

    # Sort by strongest impact
    contribution_df["abs_val"] = contribution_df["Impact Value"].abs()
    contribution_df = contribution_df.sort_values("abs_val", ascending=False)
    contribution_df = contribution_df.drop(columns=["abs_val"])

    st.subheader("📋 Feature Contribution (Simple View)")
    st.dataframe(contribution_df)

    # ----------------------------
    # Human Explanation
    # ----------------------------
    st.subheader("🧠 Simple Explanation")

    top_feature = contribution_df.iloc[0]

    if top_feature["Impact Value"] > 0:
        st.success(
            f"The prediction is mainly influenced by {top_feature['Feature']}, "
            f"which significantly increased the biomass value."
        )
    else:
        st.warning(
            f"The prediction is mainly influenced by {top_feature['Feature']}, "
            f"which significantly decreased the biomass value."
        )

    # Overall interpretation
    st.write("### Overall Interpretation")

    positive_features = contribution_df[
        contribution_df["Impact Value"] > 0]["Feature"].tolist()

    negative_features = contribution_df[
        contribution_df["Impact Value"] < 0]["Feature"].tolist()

    if positive_features:
        st.write(f"✔ Factors increasing biomass: {', '.join(positive_features)}")

    if negative_features:
        st.write(f"❌ Factors decreasing biomass: {', '.join(negative_features)}")