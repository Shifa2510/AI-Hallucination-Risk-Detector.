import streamlit as st
import pickle
from pathlib import Path

# ==============================
# Page Configuration
# ==============================
st.set_page_config(
    page_title="AI Hallucination Risk Detector",
    page_icon="🤖",
    layout="wide"
)

# ==============================
# Load Model & Vectorizer
# ==============================
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

try:
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    with open(VECTORIZER_PATH, "rb") as file:
        vectorizer = pickle.load(file)

except FileNotFoundError:
    st.error("❌ Model or Vectorizer not found.")
    st.info("Please train the model first and ensure the .pkl files are inside the models folder.")
    st.stop()

# ==============================
# Sidebar
# ==============================
st.sidebar.title("📋 Project Information")

st.sidebar.markdown("""
### AI Hallucination Risk Detector

**Dataset**
- HaluEval Test Set

**Feature Engineering**
- TF-IDF Vectorization

**Machine Learning Model**
- Random Forest Classifier

**Purpose**
- Detect hallucinated AI responses
- Improve AI trustworthiness
""")

st.sidebar.markdown("---")

st.sidebar.info(
    "This dashboard predicts whether an AI-generated response is likely to be trustworthy or hallucinated."
)

# ==============================
# Main Title
# ==============================
st.title("🤖 AI Hallucination Risk Detector")

st.markdown("""
Welcome to the **AI Trust Dashboard**.

Enter a question and its AI-generated response to predict whether the response has a **Low** or **High Hallucination Risk**.
""")

st.divider()

# ==============================
# User Inputs
# ==============================
question = st.text_area(
    "📝 Enter Question",
    placeholder="Example: What is Artificial Intelligence?"
)

answer = st.text_area(
    "💬 Enter AI Response",
    placeholder="Paste the AI-generated response here..."
)

# ==============================
# Prediction
# ==============================
if st.button("🚀 Predict Hallucination Risk", use_container_width=True):

    if question.strip() == "" or answer.strip() == "":
        st.warning("⚠ Please enter both the question and the AI response.")
        st.stop()

    text = question + " " + answer

    vector = vectorizer.transform([text])

    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]

    st.divider()

    st.subheader("📊 Prediction Result")

    if prediction == 0:
        st.success("🟢 LOW Hallucination Risk")
    else:
        st.error("🔴 HIGH Hallucination Risk")

    st.subheader("📈 Confidence Score")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Low Risk",
            f"{probability[0]*100:.2f}%"
        )

    with col2:
        st.metric(
            "High Risk",
            f"{probability[1]*100:.2f}%"
        )

    st.subheader("💡 Risk Explanation")

    if prediction == 0:
        st.success("""
The response appears consistent with trustworthy answers in the training dataset.

This indicates a **lower probability of hallucination**.
""")
    else:
        st.warning("""
The response resembles previously hallucinated answers.

Manual verification is recommended before relying on this response.
""")

    st.subheader("🛡 Mitigation Recommendations")

    st.markdown("""
✅ Verify facts using trusted sources.

✅ Cross-check AI responses before making decisions.

✅ Use official documentation whenever possible.

✅ Review important AI outputs manually.

✅ Avoid relying solely on AI for critical information.
""")

    st.subheader("📋 Model Information")

    st.info("""
**Dataset:** HaluEval Test Set

**Feature Engineering:** TF-IDF Vectorization

**Classifier:** Random Forest

**Labels**
- 0 → Low Hallucination Risk
- 1 → High Hallucination Risk
""")

st.divider()

st.caption("Developed as part of the AI & ML Internship Project")