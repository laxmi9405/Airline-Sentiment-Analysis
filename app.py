import streamlit as st
import joblib
import re
import html
import pandas as pd

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="Airline Sentiment Studio",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 4%, rgba(71, 132, 201, 0.15), transparent 28%),
            radial-gradient(circle at 95% 15%, rgba(43, 174, 155, 0.12), transparent 25%),
            #f4f7fb;
    }

    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0.75);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }

    .hero {
        background: linear-gradient(120deg, #102a43 0%, #174a70 55%, #147d83 100%);
        padding: 2.2rem 2.4rem;
        border-radius: 25px;
        color: white;
        box-shadow: 0 16px 38px rgba(16, 42, 67, 0.18);
        position: relative;
        overflow: hidden;
        margin-bottom: 1.4rem;
    }

    .hero:after {
        content: "✈";
        position: absolute;
        right: 5%;
        top: -35px;
        font-size: 190px;
        opacity: 0.10;
        transform: rotate(-12deg);
    }

    .hero-kicker {
        color: #9ee7dc;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: 0.75rem;
        font-weight: 800;
        margin-bottom: 0.55rem;
    }

    .hero h1 {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.12;
        margin: 0;
        font-weight: 800;
    }

    .hero p {
        color: #dceaf4;
        font-size: 1.02rem;
        max-width: 650px;
        margin: 0.8rem 0 0 0;
    }

    .section-heading {
        color: #17324d;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.25rem;
        margin: 0.5rem 0 0.2rem 0;
    }

    .section-sub {
        color: #64788b;
        font-size: 0.9rem;
        margin-bottom: 0.9rem;
    }

    .metric-card {
        background: rgba(255,255,255,0.92);
        border: 1px solid #e3ebf2;
        border-radius: 17px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 6px 18px rgba(29, 58, 82, 0.05);
        min-height: 112px;
    }

    .metric-label {
        color: #708397;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }

    .metric-value {
        color: #17324d;
        font-family: 'Manrope', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: 0.25rem;
    }

    .metric-note {
        color: #8192a2;
        font-size: 0.78rem;
        margin-top: 0.1rem;
    }

    .panel {
        background: rgba(255,255,255,0.94);
        border: 1px solid #e2eaf1;
        border-radius: 20px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 8px 22px rgba(29, 58, 82, 0.045);
    }

    .result-card {
        border-radius: 20px;
        padding: 1.35rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.55);
        box-shadow: 0 10px 25px rgba(25, 50, 75, 0.08);
        margin: 0.5rem 0 1rem 0;
    }

    .result-emoji {
        font-size: 2.7rem;
        line-height: 1.2;
    }

    .result-label {
        font-family: 'Manrope', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0.35rem 0 0.15rem 0;
    }

    .result-caption {
        font-size: 0.88rem;
        opacity: 0.8;
    }

    div.stButton > button {
        border: 0;
        border-radius: 12px;
        min-height: 3rem;
        font-weight: 800;
        background: linear-gradient(100deg, #176b87, #15988f);
        color: white;
        box-shadow: 0 7px 16px rgba(21, 125, 137, 0.18);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    div.stButton > button:hover {
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(21, 125, 137, 0.25);
        border: 0;
    }

    div[data-testid="stTextArea"] textarea {
        border-radius: 14px;
        border: 1px solid #d8e3ec;
        background: #fbfdff;
        font-size: 0.98rem;
    }

    .footer {
        color: #8293a3;
        text-align: center;
        font-size: 0.8rem;
        padding: 1rem 0 0.2rem 0;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102a43, #173f5c);
    }

    [data-testid="stSidebar"] * {
        color: #edf6fb !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.2);
    }

    @media (max-width: 700px) {
        .hero { padding: 1.5rem; }
        .hero:after { font-size: 110px; right: 2%; top: 5px; }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================================
# MODEL LOADING
# ==========================================================
@st.cache_resource
def load_model():
    artifacts = joblib.load("airline_sentiment_model.pkl")
    return artifacts["model"], artifacts["tfidf"]


try:
    model, tfidf = load_model()
except FileNotFoundError:
    st.error(
        "Model file not found. Keep airline_sentiment_model.pkl "
        "in the same folder as app.py."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# ==========================================================
# TEXT PREPROCESSING
# Keep this consistent with the preprocessing used in training.
# ==========================================================
def clean_text(text):
    text = str(text)
    text = html.unescape(text)
    text = text.lower()

    contractions = {
        "can't": "cannot",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "wasn't": "was not",
        "aren't": "are not",
        "weren't": "were not",
        "couldn't": "could not",
        "wouldn't": "would not",
        "shouldn't": "should not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not"
    }

    for word, replacement in contractions.items():
        text = text.replace(word, replacement)

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================================================
# SIDEBAR
# ==========================================================
with st.sidebar:
    st.markdown("## ✈️ Sentiment Studio")
    st.caption("AIRLINE CUSTOMER EXPERIENCE")
    st.divider()

    st.markdown("### 🧠 About this project")
    st.write(
        "This application uses a trained Machine Learning model "
        "to classify airline-related tweets into three sentiment classes."
    )

    st.markdown("### ⚙️ Model details")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Vectorization:** TF-IDF (unigrams + bigrams)")
    st.write("**Test accuracy:** 79.66%")

    st.divider()
    st.markdown("### 🎯 Sentiment guide")
    st.write("🟢 Positive — Satisfied experience")
    st.write("🟡 Neutral — Informational or mixed")
    st.write("🔴 Negative — Dissatisfied experience")

    st.divider()
    st.caption("Built with Python · Scikit-learn · Streamlit")


# ==========================================================
# HERO HEADER
# ==========================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">AI-powered customer insights</div>
        <h1>Airline Sentiment<br>Analysis Studio</h1>
        <p>
            Turn customer tweets into meaningful insights.
            Enter an airline experience and let the model identify
            the sentiment behind the words.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# TOP METRICS
# ==========================================================
m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">Cleaned dataset</div>
            <div class="metric-value">14,427</div>
            <div class="metric-note">Tweets used in this project</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m2:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">Selected model</div>
            <div class="metric-value">Logistic Regression</div>
            <div class="metric-note">Best macro F1 among tested models</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m3:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-label">Test accuracy</div>
            <div class="metric-value">79.66%</div>
            <div class="metric-note">Evaluation on held-out test data</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.write("")
st.markdown('<div class="section-heading">🔎 Analyze a customer tweet</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Paste a tweet below, or choose an example to try the application.</div>',
    unsafe_allow_html=True
)

# Example tweet buttons
examples = {
    "😊 Positive example": "The flight was amazing and the staff was very helpful",
    "😞 Negative example": "My flight was cancelled and customer service was terrible",
    "😐 Neutral example": "My flight is scheduled to depart tomorrow afternoon"
}

if "tweet_input" not in st.session_state:
    st.session_state.tweet_input = ""

example_cols = st.columns(3)
for column, (label, example_text) in zip(example_cols, examples.items()):
    with column:
        if st.button(label, use_container_width=True):
            st.session_state.tweet_input = example_text

tweet = st.text_area(
    "Your tweet",
    key="tweet_input",
    height=135,
    placeholder="Example: The flight was amazing and the staff was very helpful..."
)

analyze = st.button("✨ Analyze sentiment", type="primary", use_container_width=True)

# ==========================================================
# PREDICTION AND RESULTS
# ==========================================================
if analyze:
    if not tweet.strip():
        st.warning("Please enter a tweet before analyzing.")
    else:
        processed_tweet = clean_text(tweet)

        if not processed_tweet:
            st.warning("Please enter meaningful text.")
        else:
            tweet_vector = tfidf.transform([processed_tweet])
            prediction = model.predict(tweet_vector)[0]
            probabilities = model.predict_proba(tweet_vector)[0]
            class_names = model.classes_
            confidence = float(max(probabilities) * 100)

            sentiment_details = {
                "positive": {
                    "emoji": "😊",
                    "label": "Positive sentiment",
                    "background": "#e7f6ee",
                    "color": "#167647",
                    "caption": "This tweet expresses a positive customer experience."
                },
                "negative": {
                    "emoji": "😞",
                    "label": "Negative sentiment",
                    "background": "#fff0ef",
                    "color": "#c43d3d",
                    "caption": "This tweet expresses dissatisfaction or a complaint."
                },
                "neutral": {
                    "emoji": "😐",
                    "label": "Neutral sentiment",
                    "background": "#fff7df",
                    "color": "#956b00",
                    "caption": "This tweet appears informational or neither strongly positive nor negative."
                }
            }

            result = sentiment_details.get(prediction, {
                "emoji": "📊",
                "label": str(prediction).title(),
                "background": "#edf3f8",
                "color": "#17324d",
                "caption": "Predicted sentiment from the trained model."
            })

            st.write("")
            st.markdown('<div class="section-heading">📊 Your analysis result</div>', unsafe_allow_html=True)

            left, right = st.columns([1.05, 1.4], gap="large")

            with left:
                st.markdown(
                    f"""
                    <div class="result-card" style="background:{result['background']};">
                        <div class="result-emoji">{result['emoji']}</div>
                        <div class="result-label" style="color:{result['color']};">
                            {result['label']}
                        </div>
                        <div class="result-caption" style="color:{result['color']};">
                            {result['caption']}
                        </div>
                        <div style="font-size:1.65rem;font-weight:800;color:{result['color']};margin-top:1rem;">
                            {confidence:.1f}%
                        </div>
                        <div style="font-size:0.78rem;color:{result['color']};">
                            Model confidence for predicted class
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with right:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown("#### Sentiment probability breakdown")
                st.caption("The model's probability estimate for each class.")

                color_map = {
                    "negative": "#df6868",
                    "neutral": "#e0b34e",
                    "positive": "#35a77a"
                }

                for label, probability in zip(class_names, probabilities):
                    label_text = str(label).capitalize()
                    st.markdown(
                        f"**{label_text}** · {probability * 100:.2f}%"
                    )
                    st.progress(float(probability))
                st.markdown("</div>", unsafe_allow_html=True)

            with st.expander("🧹 View preprocessed tweet"):
                st.write(processed_tweet)

            st.caption(
                "Note: Confidence is the model's estimated class probability, "
                "not a guarantee that the prediction is correct."
            )


# ==========================================================
# FOOTER
# ==========================================================
st.write("")
st.divider()
st.markdown(
    """
    <div class="footer">
        AIRLINE SENTIMENT ANALYSIS STUDIO<br>
        Developed using Python · Scikit-learn · TF-IDF · Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
