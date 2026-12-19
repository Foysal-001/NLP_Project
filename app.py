import streamlit as st
import pandas as pd
from prediction_utils import predict_tweet

st.set_page_config(
    page_title="HumAID | Disaster Tweet Classifier",
    page_icon="🚨",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F4F7FA;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
    color: #142B42;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

[data-testid="stSidebar"] {
    background-color: #11263D;
}

[data-testid="stSidebar"] * {
    color: #F1F5F9;
}

[data-testid="stSidebar"] .stRadio label {
    color: #E2EAF2;
    font-weight: 500;
}

.hero {
    background: linear-gradient(120deg, #11263D, #1B455A);
    padding: 38px;
    border-radius: 18px;
    margin-bottom: 30px;
    color: white;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #D5E4EC;
    font-size: 16px;
    line-height: 1.7;
}

.section-label {
    color: #0D9488;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.result-card {
    background: white;
    border: 1px solid #E1E9EF;
    border-radius: 16px;
    padding: 24px;
    min-height: 145px;
    box-shadow: 0 4px 15px rgba(20, 43, 66, 0.04);
}

.result-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 12px;
}

.result-value {
    color: #0F766E;
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    overflow-wrap: anywhere;
}

.stButton > button {
    background: #0D9488;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 25px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    background: #0F766E;
    color: white;
    border: none;
}

div[data-testid="stTextArea"] textarea {
    border-radius: 10px;
    border: 1px solid #D5E0E8;
}

div[data-testid="stSelectbox"] > div {
    border-radius: 9px;
}

hr {
    border-color: #E1E9EF;
}

.footer {
    color: #8493A2;
    font-size: 12px;
    text-align: center;
    padding-top: 35px;
}
</style>
""", unsafe_allow_html=True)


with st.sidebar:
    st.markdown("# 🚨 HumAID")
    st.caption("DISASTER INFORMATION CLASSIFICATION")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Tweet Classification"],
        label_visibility="visible"
    )

    st.divider()

    st.markdown(
        "<p style='font-size:12px;color:#AFC3D3;'>"
        "An NLP-based humanitarian information classification system."
        "</p>",
        unsafe_allow_html=True
    )


if page == "Tweet Classification":

    st.markdown("""
    <div class="hero">
        <div class="section-label">HUMANITARIAN INFORMATION ANALYSIS</div>
        <h1>Understand the Message.</h1>
        <p>
            Analyze disaster-related tweets using Natural Language Processing
            and identify the humanitarian information they contain.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Tweet Classification")
    st.write(
        "Enter a tweet below and select a trained model to classify its content."
    )

    tweet = st.text_area(
        "Tweet text",
        placeholder="Example: Flood victims urgently need food and clean water...",
        height=150
    )

    model = st.selectbox(
        "Select classification model",
        [
            "Logistic Regression",
            "SimpleRNN",
            "Bidirectional SimpleRNN"
        ]
    )

    if st.button("🚀 Analyze Tweet", type="primary", use_container_width=True):

        if tweet.strip():

            try:
                with st.spinner("Analyzing tweet..."):

                    predicted_class, confidence, class_probabilities = predict_tweet(tweet, model)

                st.divider()

                st.markdown(
                    '<div class="section-label">ANALYSIS RESULT</div>',
                    unsafe_allow_html=True
                )

                st.markdown("## Classification Complete")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">PREDICTED HUMANITARIAN CATEGORY</div>
                        <div class="result-value">{predicted_class.replace('_', ' ').title()}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with col2:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">PREDICTION CONFIDENCE</div>
                        <div class="result-value">{confidence * 100:.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.write("")
                st.caption("Prediction confidence")
                st.progress(float(confidence))

                probability_df = pd.DataFrame({
                    "Probability (%)": {
                        name.replace("_", " ").title(): probability * 100
                        for name, probability in class_probabilities.items()
                    }
                }).sort_values("Probability (%)", ascending=False)

                st.markdown("### Probability Distribution")
                st.write("Probability assigned to each humanitarian category:")
                st.bar_chart(probability_df)

                with st.expander("View analysis details"):
                    st.write("**Original tweet:**")
                    st.write(tweet)
                    st.write("**Classification model:**")
                    st.write(model)

            except Exception as e:
                st.error(f"Prediction error: {e}")

        else:
            st.warning("Please enter a tweet before analyzing.")

    st.markdown(
        '<div class="footer">HumAID | Disaster Tweet Classification System</div>',
        unsafe_allow_html=True
    )


