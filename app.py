
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="BankSense AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Dataset" / "bank-additional-full.csv"
MODEL_PATH = BASE_DIR / "Outputs" / "best_bank_marketing_model.pkl"
REPORT_PATH = BASE_DIR / "Outputs" / "Model_Comparison_Table.csv"
IMPORTANCE_PATH = BASE_DIR / "Outputs" / "feature_importance.png"

# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F3F6FC;
}

[data-testid="stSidebar"] {
    background-color: #10243A;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 40px;
    font-weight: 800;
    color: #10243A;
}

.subtitle {
    color: #64748B;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

.stButton button, .stFormSubmitButton button {
    background-color: #10243A;
    color: white;
    border-radius: 8px;
    font-weight: 600;
}

.stDownloadButton button {
    background-color: #D6A84F;
    color: #10243A;
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD DATASET AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep=";")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset loading failed: {e}")
    st.stop()

model = None

if MODEL_PATH.exists():
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.info(
            "Check whether the scikit-learn version matches "
            "the training environment."
        )

# ==========================================
# 4. SESSION STATE
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏦 BANKSENSE AI")
st.sidebar.caption("Banking Intelligence Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Dashboard",
        "AI Prediction Studio",
        "Customer Analytics",
        "Model Insights",
        "Prediction History"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Portuguese Bank Marketing")
st.sidebar.caption("Machine Learning Project")
st.sidebar.info("Intelligent Customer Subscription Analysis")

# ==========================================
# 6. MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">BankSense AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Customer Subscription Prediction Platform'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# 7. EXECUTIVE DASHBOARD
# ==========================================

if page == "Executive Dashboard":

    st.subheader("📊 Executive Overview")

    st.write(
        "Explore customer information and term deposit "
        "subscription trends."
    )

    total = len(df)
    subscribed = int((df["y"] == "yes").sum())
    not_subscribed = int((df["y"] == "no").sum())

    rate = subscribed / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Subscribed Customers", f"{subscribed:,}")
    c3.metric("Not Subscribed", f"{not_subscribed:,}")
    c4.metric("Subscription Rate", f"{rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("### Subscription Distribution")

        counts = (
            df["y"]
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            counts,
            names="Status",
            values="Customers",
            hole=0.55,
            color="Status",
            color_discrete_map={
                "yes": "#D6A84F",
                "no": "#183B5B"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("### Customer Age Distribution")

        fig = px.histogram(
            df,
            x="age",
            color="y",
            nbins=30,
            color_discrete_map={
                "yes": "#D6A84F",
                "no": "#183B5B"
            },
            labels={"y": "Subscription Status"}
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

# ==========================================
# 8. AI PREDICTION STUDIO
# ==========================================

elif page == "AI Prediction Studio":

    st.subheader("🤖 AI Prediction Studio")

    st.write(
        "Enter customer details to estimate the likelihood "
        "of subscribing to a bank term deposit."
    )

    if model is None:
        st.error(
            "The trained model could not be loaded. "
            "Check the Outputs folder."
        )
        st.stop()

    feature_columns = [
        col for col in df.columns
        if col not in ["y", "duration"]
    ]

    with st.form("customer_prediction_form"):

        st.markdown("### Customer Profile")

        input_values = {}

        col1, col2, col3 = st.columns(3)

        for i, feature in enumerate(feature_columns):

            current_col = [col1, col2, col3][i % 3]

            with current_col:

                label = feature.replace(".", " ").title()

                if pd.api.types.is_numeric_dtype(df[feature]):

                    default_value = float(df[feature].median())

                    if pd.api.types.is_integer_dtype(df[feature]):

                        input_values[feature] = st.number_input(
                            label,
                            value=int(default_value),
                            step=1,
                            key=f"prediction_{feature}"
                        )

                    else:

                        input_values[feature] = st.number_input(
                            label,
                            value=default_value,
                            format="%.3f",
                            key=f"prediction_{feature}"
                        )

                else:

                    options = sorted(
                        df[feature]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    input_values[feature] = st.selectbox(
                        label,
                        options,
                        key=f"prediction_{feature}"
                    )

        st.divider()

        submitted = st.form_submit_button(
            "Predict Customer Subscription",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        try:

            prediction = model.predict(input_df)[0]

            probabilities = model.predict_proba(input_df)[0]

            classes = list(model.classes_)
            yes_index = classes.index("yes")

            probability = (
                float(probabilities[yes_index]) * 100
            )

            prediction_time = datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            )

            st.divider()
            st.markdown("### 🎯 Prediction Result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                if prediction == "yes":
                    st.success("✅ Likely to Subscribe")
                else:
                    st.warning("⚠️ Unlikely to Subscribe")

            with result_col2:

                st.metric(
                    "Subscription Probability",
                    f"{probability:.2f}%"
                )

            st.progress(probability / 100)

            if prediction == "yes":
                st.success(
                    "The model estimates a higher likelihood "
                    "of term deposit subscription."
                )
            else:
                st.warning(
                    "The model estimates a lower likelihood "
                    "of term deposit subscription."
                )

            st.info(
                "This is a machine learning estimate, "
                "not a guarantee of customer behaviour."
            )

            # INDIVIDUAL PREDICTION REPORT

            report_data = input_values.copy()

            report_data["Predicted Result"] = prediction
            report_data["Subscription Probability (%)"] = round(
                probability, 2
            )
            report_data["Prediction Date & Time"] = prediction_time

            report_df = pd.DataFrame([report_data])

            csv_report = report_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Individual Prediction Report",
                data=csv_report,
                file_name="BankSense_Customer_Prediction_Report.csv",
                mime="text/csv",
                use_container_width=True
            )

            # SAVE PREDICTION HISTORY

            history_record = {
                "Customer Age": input_values["age"],
                "Predicted Result": prediction,
                "Subscription Probability (%)": round(
                    probability, 2
                ),
                "Prediction Date & Time": prediction_time
            }

            st.session_state.prediction_history.append(
                history_record
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")

# ==========================================
# 9. CUSTOMER ANALYTICS
# ==========================================

elif page == "Customer Analytics":

    st.subheader("📈 Customer Analytics")

    st.write(
        "Understand customer behaviour through "
        "interactive visualizations."
    )

    left, right = st.columns(2)

    with left:

        st.markdown("### Subscription by Job")

        job_data = (
            df.groupby(["job", "y"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            job_data,
            x="job",
            y="Customers",
            color="y",
            barmode="group",
            color_discrete_map={
                "yes": "#D6A84F",
                "no": "#183B5B"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.markdown("### Subscription by Education")

        education_data = (
            df.groupby(["education", "y"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            education_data,
            x="education",
            y="Customers",
            color="y",
            barmode="group",
            color_discrete_map={
                "yes": "#D6A84F",
                "no": "#183B5B"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown("### Subscription by Previous Campaign Outcome")

    outcome_data = (
        df.groupby(["poutcome", "y"])
        .size()
        .reset_index(name="Customers")
    )

    fig = px.bar(
        outcome_data,
        x="poutcome",
        y="Customers",
        color="y",
        barmode="group",
        color_discrete_map={
            "yes": "#D6A84F",
            "no": "#183B5B"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 10. MODEL INSIGHTS
# ==========================================

elif page == "Model Insights":

    st.subheader("🧠 Model Performance Insights")

    if REPORT_PATH.exists():

        results = pd.read_csv(REPORT_PATH)

        st.markdown("### Model Comparison Table")

        st.dataframe(
            results,
            use_container_width=True
        )

        if (
            "PR-AUC" in results.columns
            and "Model" in results.columns
        ):

            fig = px.bar(
                results,
                x="Model",
                y="PR-AUC",
                title="Model Comparison - PR-AUC",
                text_auto=".3f",
                color="PR-AUC",
                color_continuous_scale="Blues"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.warning(
            "Model comparison table was not found."
        )

    if IMPORTANCE_PATH.exists():

        st.markdown("### Feature Importance")

        st.image(
            str(IMPORTANCE_PATH),
            caption="Important features identified during model analysis",
            use_container_width=True
        )

    else:

        st.info(
            "Feature importance image is not available."
        )

    if model is None:

        st.warning(
            "The trained prediction model is not currently loaded."
        )

# ==========================================
# 11. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.subheader("📋 Prediction History")

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        total_predictions = len(history_df)

        yes_predictions = (
            history_df["Predicted Result"] == "yes"
        ).sum()

        no_predictions = (
            history_df["Predicted Result"] == "no"
        ).sum()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Predictions",
            total_predictions
        )

        c2.metric(
            "Likely to Subscribe",
            int(yes_predictions)
        )

        c3.metric(
            "Unlikely to Subscribe",
            int(no_predictions)
        )

        st.divider()

        st.markdown("### Customer Prediction Records")

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Complete Prediction History",
            data=csv_data,
            file_name="BankSense_Prediction_History.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear Prediction History"):

            st.session_state.prediction_history = []

            st.rerun()

    else:

        st.info(
            "No predictions have been recorded yet. "
            "Visit AI Prediction Studio to make your first prediction."
        )

# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748B;">
        <b>BankSense AI</b><br>
        Portuguese Bank Marketing<br>
        Machine Learning Based Customer Intelligence
    </div>
    """,
    unsafe_allow_html=True
)
