
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Smartphone Addiction Prediction",
    page_icon="📱",
    layout="wide"
)

# Load models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    preprocessor = joblib.load(
        os.path.join(BASE_DIR, "preprocessor.pkl")
    )

    model = joblib.load(
        os.path.join(BASE_DIR, "final_model.pkl")
    )

    return preprocessor, model

preprocessor, model = load_models()

# Application title
st.title("📱 Smartphone Addiction Prediction")

st.write(
    "Enter smartphone usage information to predict "
    "the likelihood of smartphone addiction."
)

st.divider()

# Input form
st.header("User Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=35,
            value=24
        )

        daily_screen = st.number_input(
            "Daily Screen Time (Hours)",
            0.5, 15.0, 7.0
        )

        social_media = st.number_input(
            "Social Media Hours",
            0.0, 8.0, 2.5
        )

        gaming = st.number_input(
            "Gaming Hours",
            0.0, 4.0, 1.5
        )

        work_study = st.number_input(
            "Work/Study Hours",
            0.0, 6.0, 3.0
        )

        sleep = st.number_input(
            "Sleep Hours",
            4.5, 9.0, 7.0
        )

    with col2:
        notifications = st.number_input(
            "Notifications Per Day",
            20, 250, 145
        )

        app_opens = st.number_input(
            "App Opens Per Day",
            15, 180, 100
        )

        weekend_screen = st.number_input(
            "Weekend Screen Time",
            0.51, 17.56, 9.5
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"]
        )

        stress = st.selectbox(
            "Stress Level",
            ["High", "Low", "Medium"]
        )

        academic_impact = st.selectbox(
            "Academic/Work Impact",
            ["No", "Yes"]
        )

    submitted = st.form_submit_button(
        "Predict Addiction",
        use_container_width=True
    )

# Prediction
if submitted:

    input_data = pd.DataFrame([{
        "age": age,
        "daily_screen_time_hours": daily_screen,
        "social_media_hours": social_media,
        "gaming_hours": gaming,
        "work_study_hours": work_study,
        "sleep_hours": sleep,
        "notifications_per_day": notifications,
        "app_opens_per_day": app_opens,
        "weekend_screen_time": weekend_screen,
        "gender": gender,
        "stress_level": stress,
        "academic_work_impact": academic_impact
    }])

    # Preprocessing
    processed_data = preprocessor.transform(input_data)

    # Prediction
    prediction = model.predict(processed_data)[0]

    probability = model.predict_proba(
        processed_data
    )[0][1]

    st.divider()

    st.header("Prediction Result")

    st.metric(
        "Addiction Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error("Prediction: Addicted")
    else:
        st.success("Prediction: Not Addicted")

    st.progress(float(probability))

    st.caption(
        "This is an educational machine learning prediction, "
        "not a medical diagnosis."
    )

    # SHAP Explanation
    st.divider()

    st.header("Understanding the Prediction")

    import shap
    import matplotlib.pyplot as plt
    import numpy as np

    @st.cache_resource
    def load_explainer(_model):
        return shap.TreeExplainer(_model)

    explainer = load_explainer(model)

    # Convert processed input to dense array
    processed_array = (
        processed_data.toarray()
        if hasattr(processed_data, "toarray")
        else np.asarray(processed_data)
    )

    # Calculate SHAP values
    shap_values = explainer.shap_values(processed_array)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    feature_names = preprocessor.get_feature_names_out()

    # Create SHAP explanation
    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=float(np.asarray(explainer.expected_value).flatten()[-1]),
        data=processed_array[0],
        feature_names=feature_names
    )

    st.write(
        "The following chart shows how different features "
        "influenced this prediction."
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    shap.plots.waterfall(
        explanation,
        max_display=12,
        show=False
    )

    st.pyplot(plt.gcf())
    plt.close()

    st.caption(
        "Positive SHAP values push the prediction toward "
        "Addicted, while negative values push it toward "
        "Not Addicted. SHAP values represent contributions "
        "to the model's raw output, not probability percentages."
    )

st.divider()

with st.expander("About This Project"):

    st.subheader("Smartphone Addiction Prediction")

    st.write("""
    This project uses machine learning to predict
    smartphone addiction based on smartphone usage
    patterns and lifestyle information.
    """)

    st.write("**Dataset:** Kaggle Playground Series S6E8")

    st.write("**Final Algorithm:** Optimized XGBoost")

    st.write("**Validation ROC AUC:** 0.9611")

    st.write("**Testing ROC AUC:** 0.9600")

    st.write("**Testing Accuracy:** 89.68%")

    st.info(
        "This application is developed for academic "
        "and educational purposes. It is not a medical "
        "diagnostic tool."
    )
