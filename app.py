# app.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from data_analysis import (
    load_data,
    crop_distribution,
    correlation_graph
)

from main import predict_crop

from accuracy import (
    get_accuracy,
    get_classification_report,
    get_confusion_matrix
)


# Page Configuration
st.set_page_config(
    page_title="Crop Recommendation AI",
    page_icon="🌱",
    layout="wide"
)


# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #f5f9f5;
}

h1 {
    color: #228B22;
}

h2 {
    color: #228B22;
}

</style>
""", unsafe_allow_html=True)


# Dashboard Title
st.title("🌱 Crop Recommendation AI")

st.subheader("Smart Agriculture Using Machine Learning")

st.write(
    "This project recommends suitable crops "
    "based on soil nutrients and environmental conditions."
)


# Load Dataset
data = load_data()


# Sidebar
st.sidebar.title("🌱 Navigation")

page = st.sidebar.selectbox(
    "Select Section",
    [
        "Dashboard",
        "Data Analysis",
        "Model Accuracy",
        "Crop Prediction"
    ]
)


# ==================================
# DASHBOARD
# ==================================

if page == "Dashboard":

    st.header("Project Dashboard")

    # Dataset Information
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(data))

    col2.metric(
        "Total Crops",
        data["label"].nunique()
    )

    col3.metric(
        "Total Features",
        len(data.select_dtypes(include="number").columns)
    )

    st.divider()

    # Model Information
    st.subheader("Machine Learning Model")

    col1, col2 = st.columns(2)

    col1.info("Algorithm: Random Forest Classifier")

    col2.success("Model: Trained and Saved")

    st.divider()

    # Dataset Preview
    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.divider()

    # Crop Distribution
    st.subheader("Crop Distribution")

    fig = crop_distribution()

    st.pyplot(fig)
    plt.close(fig)


# ==================================
# DATA ANALYSIS
# ==================================

elif page == "Data Analysis":

    st.header("📊 Data Analysis")

    st.write("Explore the Crop Recommendation Dataset.")

    # Dataset Information
    col1, col2 = st.columns(2)

    col1.metric("Rows", data.shape[0])

    col2.metric("Columns", data.shape[1])

    st.subheader("First Five Records")

    st.dataframe(data.head())

    st.subheader("Statistical Information")

    st.dataframe(data.describe())

    st.subheader("Missing Values")

    st.dataframe(data.isnull().sum())

    st.divider()

    # Crop Distribution Graph
    st.subheader("1. Crop Distribution")

    fig = crop_distribution()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Correlation Heatmap
    st.subheader("2. Correlation Heatmap")

    fig = correlation_graph()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Feature Distribution
    st.subheader("3. Feature Distribution")

    numeric_data = data.select_dtypes(include="number")

    fig, axes = plt.subplots(
        2, 4,
        figsize=(14, 8)
    )

    for ax, column in zip(axes.flat, numeric_data.columns):

        sns.histplot(
            data[column],
            bins=20,
            kde=True,
            ax=ax
        )

        ax.set_title(column)

    for ax in axes.flat[len(numeric_data.columns):]:
        ax.set_visible(False)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ==================================
# MODEL ACCURACY
# ==================================

elif page == "Model Accuracy":

    st.header("🎯 Model Performance")

    accuracy = get_accuracy()

    st.metric(
        "Model Accuracy",
        f"{accuracy:.2f}%"
    )

    st.progress(min(int(accuracy), 100))

    st.divider()

    # Classification Report
    st.subheader("Classification Report")

    report = get_classification_report()

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.style.format("{:.2f}"),
        use_container_width=True
    )

    st.divider()

    # Confusion Matrix
    st.subheader("Confusion Matrix")

    cm = get_confusion_matrix()

    labels = sorted(data["label"].unique())

    fig, ax = plt.subplots(figsize=(14, 10))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax
    )

    ax.set_xlabel("Predicted Crop")
    ax.set_ylabel("Actual Crop")
    ax.set_title("Confusion Matrix")

    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ==================================
# CROP PREDICTION
# ==================================

elif page == "Crop Prediction":

    st.header("🌾 Crop Recommendation")

    st.write(
        "Enter the soil and weather conditions "
        "to get a suitable crop recommendation."
    )

    col1, col2 = st.columns(2)

    with col1:

        N = st.number_input(
            "Nitrogen (N)",
            min_value=0.0,
            value=90.0
        )

        P = st.number_input(
            "Phosphorus (P)",
            min_value=0.0,
            value=42.0
        )

        K = st.number_input(
            "Potassium (K)",
            min_value=0.0,
            value=43.0
        )

        temperature = st.number_input(
            "Temperature (°C)",
            value=25.0
        )

    with col2:

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0
        )

        ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=6.5
        )

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=200.0
        )

    st.divider()

    if st.button(
        "🌱 Predict Suitable Crop",
        use_container_width=True
    ):

        try:

            result = predict_crop(
                N,
                P,
                K,
                temperature,
                humidity,
                ph,
                rainfall
            )

            st.success("Crop Prediction Completed!")

            st.subheader("Recommended Crop")

            st.title(f"🌾 {result.upper()}")

            st.balloons()

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# ==================================
# FOOTER
# ==================================

st.sidebar.divider()

st.sidebar.caption(
    "Crop Recommendation AI | Machine Learning Project"
)