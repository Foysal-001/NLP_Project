import streamlit as st
import sys
import subprocess

st.title("Deployment Diagnostics")

st.write("Python:", sys.version)
st.write("Executable:", sys.executable)

result = subprocess.run(
    [sys.executable, "-m", "pip", "show", "joblib"],
    capture_output=True,
    text=True
)

st.code(result.stdout)
st.code(result.stderr)

try:
    import joblib
    st.success(f"Joblib imported: {joblib.__version__}")
except Exception as e:
    st.exception(e)

st.stop()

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
    background: #F3F6FA;
}

.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
    color: #142B42;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10263D 0%, #183B50 100%);
}

[data-testid="stSidebar"] * {
    color: #F1F5F9;
}

[data-testid="stSidebar"] .stRadio label {
    color: #E2EAF2;
    font-weight: 600;
}

.hero {
    background: linear-gradient(120deg, #10263D 0%, #1B455A 65%, #176B70 100%);
    padding: 42px;
    border-radius: 20px;
    margin-bottom: 32px;
    box-shadow: 0 12px 30px rgba(16, 38, 61, 0.12);
}

.hero-tag {
    color: #5EEAD4;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2.5px;
    margin-bottom: 14px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 40px;
    font-weight: 800;
    margin: 0 0 12px 0;
}

.hero p {
    color: #D6E5ED;
    font-size: 16px;
    line-height: 1.8;
    max-width: 700px;
    margin-bottom: 0;
}

.section-tag {
    color: #0D9488;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 7px;
}

.intro-text {
    color: #64748B;
    font-size: 14px;
    margin-bottom: 22px;
}

div[data-testid="stTextArea"] textarea {
    background: #FFFFFF;
    border: 1px solid #D8E2EB;
    border-radius: 12px;
    color: #142B42;
    font-size: 15px;
    padding: 15px;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: #0D9488;
    box-shadow: 0 0 0 2px rgba(13, 148, 136, 0.12);
}

div[data-testid="stSelectbox"] > div {
    border-radius: 10px;
}

.stButton > button {
    background: linear-gradient(100deg, #0D9488, #0F766E);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 700;
    font-size: 15px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #115E59;
    color: white;
    border: none;
}

.result-card {
    background: #FFFFFF;
    border: 1px solid #E1E9EF;
    border-radius: 16px;
    padding: 24px;
    min-height: 145px;
    box-shadow: 0 5px 18px rgba(20, 43, 66, 0.045);
}

.result-label {
    color: #64748B;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 14px;
}

.result-value {
    color: #0F766E;
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    overflow-wrap: anywhere;
}

.result-heading {
    font-family: 'Manrope', sans-serif;
    color: #142B42;
    font-size: 23px;
    font-weight: 800;
}

.result-caption {
    color: #64748B;
    font-size: 13px;
}

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E1E9EF;
    border-radius: 12px;
}

hr {
    border-color: #E1E9EF;
    margin-top: 28px;
    margin-bottom: 28px;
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

    st.markdown("### Navigation")

    page = st.radio(
        "NAVIGATION",
        ["Tweet Classification"],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        """
        <div style="padding: 8px 2px;">
            <p style="font-size:12px;color:#5EEAD4;font-weight:700;letter-spacing:1px;">
                ABOUT THE PROJECT
            </p>
            <p style="font-size:13px;color:#C5D5E1;line-height:1.8;">
                An NLP-based humanitarian information classification
                system designed to identify useful information
                from disaster-related tweets.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


if page == "Tweet Classification":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">HUMANITARIAN INFORMATION ANALYSIS</div>
        <h1>Understand the Message.</h1>
        <p>
            Analyze disaster-related tweets using Natural Language Processing
            and identify the humanitarian information they contain.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-tag">CLASSIFICATION WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown("## Tweet Classification")
    st.markdown(
        '<div class="intro-text">Enter a disaster-related tweet and choose a trained machine learning model.</div>',
        unsafe_allow_html=True
    )

    tweet = st.text_area(
        "Tweet text",
        placeholder="Example: Flood victims urgently need food and clean water...",
        height=160
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        model = st.selectbox(
            "Select classification model",
            [
                "Logistic Regression",
                "SimpleRNN",
                "Bidirectional SimpleRNN",
                "LSTM",
                "BiLSTM"
            ]
        )

    with col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        

    if st.button("🚀  Analyze Tweet", type="primary", use_container_width=True):

        if tweet.strip():

            try:
                with st.spinner("Analyzing tweet..."):

                    predicted_class, confidence, class_probabilities = predict_tweet(
                        tweet, model
                    )

                st.divider()

                st.markdown(
                    '<div class="section-tag">ANALYSIS RESULT</div>',
                    unsafe_allow_html=True
                )

                st.markdown('<div class="result-heading">Classification Complete</div>', unsafe_allow_html=True)
                st.write("")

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
                st.markdown(
                    '<div class="result-caption">Probability assigned to each humanitarian category.</div>',
                    unsafe_allow_html=True
                )

                st.bar_chart(
                    probability_df,
                    horizontal=True
                )

                with st.expander("View analysis details"):
                    st.write("**Original tweet:**")
                    st.write(tweet)
                    st.write("**Classification model:**")
                    st.write(model)
                    st.write("**Predicted category:**")
                    st.write(predicted_class.replace("_", " ").title())

            except Exception as e:
                st.error(f"Prediction error: {e}")

        else:
            st.warning("Please enter a tweet before analyzing.")

    st.markdown(
        '<div class="footer">HumAID | Disaster Tweet Classification System</div>',
        unsafe_allow_html=True
    )
