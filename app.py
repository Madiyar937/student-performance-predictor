import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# 1. Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)


# 2. Load the trained model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)


model = load_model()

# Visual styling
st.markdown("""
<style>
.stApp { background: var(--background-color); }
.hero-box {
    background: linear-gradient(135deg, #4338ca, #2563eb);
    padding: 32px;
    border-radius: 20px;
    color: white;
    margin-bottom: 20px;
    box-shadow: 0 8px 24px rgba(37,99,235,0.18);
}
.hero-title { font-size: 2.2rem; font-weight: 750; margin-bottom: 8px; }
.hero-subtitle { font-size: 1.05rem; opacity: 0.95; margin-bottom: 14px; }
.tip-box {
    background: var(--secondary-background-color, #f1f5f9);
    color: var(--text-color, #172033);
    padding: 18px;
    border-radius: 12px;
    border-left: 5px solid #6366f1;
    margin: 10px 0;
}
.result-good, .result-mid, .result-risk {
    padding: 18px; border-radius: 14px; margin: 12px 0;
}
.result-good { background: #eafaf1; color: #14532d; border-left: 6px solid #16a34a; }
.result-mid { background: #fff8e6; color: #78350f; border-left: 6px solid #d97706; }
.result-risk { background: #fdecec; color: #881337; border-left: 6px solid #dc2626; }
.result-good h4, .result-mid h4, .result-risk h4 { color: inherit; }
@media (max-width: 600px) {
    .hero-box { padding: 20px; }
    .hero-title { font-size: 1.6rem; }
}
</style>
""", unsafe_allow_html=True)


# 3. Title and description
st.markdown("""
<div class="hero-box">
    <div class="hero-title">🎓 Student Performance Predictor</div>
    <div class="hero-subtitle">
        Predict a student's final grade (G3) using academic performance,
        study habits, family background and other relevant factors.
    </div>
    <div style="font-size: 1rem; margin-top: 8px;">
        🌟 <b>Keep going — every effort you make today can improve tomorrow’s result.</b>
    </div>
</div>
""", unsafe_allow_html=True)

st.caption("Introduction to Machine Learning | Group 33")

st.divider()


# 4. Model performance
st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Model", "Linear Regression")
col2.metric("MAE", "0.7615")
col3.metric("RMSE", "1.2114")
col4.metric("R²", "0.8495")

st.divider()
def get_feedback(prediction):
    if prediction >= 16:
        return (
            "excellent",
            "🌟 Excellent predicted performance!",
            "Your estimated grade is high. Keep working consistently until the final assessment."
        )
    elif prediction >= 12:
        return (
            "good",
            "👍 Good predicted performance!",
            "You are on the right track. With a little more consistency, you can push your final grade even higher."
        )
    elif prediction >= 9:
        return (
            "mid",
            "📘 Moderate predicted performance",
            "There is room for improvement. Focus on the next assessment, reduce absences, and increase study consistency."
        )
    else:
        return (
            "risk",
            "⚠️ At-risk predicted performance",
            "Do not give up. Review difficult topics, study regularly, and ask for support before the final assessment."
        )


def generate_study_tips(g1, g2, absences, studytime, failures):
    tips = []

    if g2 < g1:
        tips.append("Your second period grade is lower than your first one. Focus especially on the next assessment to reverse the trend.")
    else:
        tips.append("Your recent academic trend looks stable or improving. Keep building on that progress.")

    if absences >= 10:
        tips.append("A high number of absences may hurt final performance. Try to attend classes more regularly.")
    else:
        tips.append("Keep up regular attendance where possible and review any missed material.")

    if studytime <= 2:
        tips.append("Increasing weekly study time could improve your final grade.")
    else:
        tips.append("Your study time is reasonable. Make sure your study sessions are regular and focused.")

    if failures >= 1:
        tips.append("Past failures suggest that extra revision and support may be especially important.")
    else:
        tips.append("No past failures is a positive sign. Keep your momentum and avoid falling behind.")

    tips.append("G1 and G2 are previous grades used by the model. If either assessment is still upcoming, prioritize preparation for it; otherwise, focus on the final assessment.")

    return tips

# 5. Student inputs
st.header("Student Information")

with st.form("prediction_form"):

    # Academic information
    st.subheader("📚 Academic Performance")

    col1, col2 = st.columns(2)

    with col1:
        g1 = st.slider("First period grade (G1)", 0, 20, 12)
        studytime = st.selectbox(
            "Weekly study time",
            [1, 2, 3, 4],
            index=1,
            format_func=lambda x: {
                1: "Less than 2 hours",
                2: "2–5 hours",
                3: "5–10 hours",
                4: "More than 10 hours"
            }[x]
        )
        failures = st.slider("Past class failures", 0, 3, 0)

    with col2:
        g2 = st.slider("Second period grade (G2)", 0, 20, 13)
        absences = st.number_input(
            "Number of absences", 0, 32, 4
        )
        traveltime = st.selectbox(
            "Travel time to school",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Less than 15 minutes",
                2: "15–30 minutes",
                3: "30–60 minutes",
                4: "More than 60 minutes"
            }[x]
        )

    # Personal information
    with st.expander("👤 Personal Information"):

        col1, col2 = st.columns(2)

        with col1:
            school = st.selectbox(
                "School",
                ["GP", "MS"]
            )
            age = st.slider("Age", 15, 22, 17)

        with col2:
            sex = st.selectbox(
                "Sex",
                ["F", "M"],
                format_func=lambda x: {
                    "F": "Female",
                    "M": "Male"
                }[x]
            )
            address = st.selectbox(
                "Home address",
                ["U", "R"],
                format_func=lambda x: {
                    "U": "Urban",
                    "R": "Rural"
                }[x]
            )

    # Family background
    with st.expander("👨‍👩‍👧 Family Background"):

        col1, col2 = st.columns(2)

        education_levels = {
            0: "None",
            1: "Primary education",
            2: "5th to 9th grade",
            3: "Secondary education",
            4: "Higher education"
        }

        jobs = [
            "at_home", "health", "other",
            "services", "teacher"
        ]

        with col1:
            famsize = st.selectbox(
                "Family size",
                ["GT3", "LE3"],
                format_func=lambda x: {
                    "GT3": "More than 3",
                    "LE3": "3 or fewer"
                }[x]
            )

            medu = st.selectbox(
                "Mother's education",
                [0, 1, 2, 3, 4],
                index=2,
                format_func=lambda x: education_levels[x]
            )

            mjob = st.selectbox(
                "Mother's job", jobs, index=2
            )

            guardian = st.selectbox(
                "Guardian",
                ["mother", "father", "other"]
            )

        with col2:
            pstatus = st.selectbox(
                "Parents' cohabitation status",
                ["T", "A"],
                format_func=lambda x: {
                    "T": "Living together",
                    "A": "Living apart"
                }[x]
            )

            fedu = st.selectbox(
                "Father's education",
                [0, 1, 2, 3, 4],
                index=2,
                format_func=lambda x: education_levels[x]
            )

            fjob = st.selectbox(
                "Father's job", jobs, index=2
            )

            famrel = st.slider(
                "Family relationship quality", 1, 5, 4
            )

    # Educational support
    with st.expander("🏫 Educational Support"):

        col1, col2 = st.columns(2)

        with col1:
            reason = st.selectbox(
                "Reason for choosing school",
                ["course", "home", "reputation", "other"]
            )

            schoolsup = st.selectbox(
                "Extra educational support", ["no", "yes"]
            )

            famsup = st.selectbox(
                "Family educational support", ["yes", "no"]
            )

            paid = st.selectbox(
                "Extra paid classes", ["no", "yes"]
            )

        with col2:
            activities = st.selectbox(
                "Extracurricular activities", ["yes", "no"]
            )

            nursery = st.selectbox(
                "Attended nursery school", ["yes", "no"]
            )

            higher = st.selectbox(
                "Wants higher education", ["yes", "no"]
            )

            internet = st.selectbox(
                "Internet access at home", ["yes", "no"]
            )

    # Lifestyle and health
    with st.expander("❤️ Lifestyle and Health"):

        col1, col2 = st.columns(2)

        with col1:
            romantic = st.selectbox(
                "In a romantic relationship", ["no", "yes"]
            )

            freetime = st.slider(
                "Free time after school", 1, 5, 3
            )

            goout = st.slider(
                "Going out with friends", 1, 5, 3
            )

        with col2:
            dalc = st.slider(
                "Workday alcohol consumption", 1, 5, 1
            )

            walc = st.slider(
                "Weekend alcohol consumption", 1, 5, 2
            )

            health = st.slider(
                "Current health status", 1, 5, 4
            )

    st.caption(
        "All collapsed sections contain editable default values. "
        "Ratings from 1 to 5 represent low to high levels."
    )

    submitted = st.form_submit_button(
        "Predict Final Grade",
        type="primary",
        width="stretch"
    )


# 6. Prediction
if submitted:

    input_data = pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": pstatus,
        "Medu": medu,
        "Fedu": fedu,
        "Mjob": mjob,
        "Fjob": fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": dalc,
        "Walc": walc,
        "health": health,
        "absences": absences,
        "G1": g1,
        "G2": g2,
        "grade_change_magnitude": abs(g2 - g1)
    }])

    prediction = float(model.predict(input_data)[0])
    prediction = max(0.0, min(20.0, prediction))
    status, title_text, description_text = get_feedback(prediction)
    tips = generate_study_tips(g1, g2, absences, studytime, failures)

    st.divider()
    st.header("Prediction Result")

    st.metric(
        "Predicted Final Grade (G3)",
        f"{prediction:.2f} / 20"
    )
    if status in ("excellent", "good"):
        css_class = "result-good"
    elif status == "mid":
        css_class = "result-mid"
    else:
        css_class = "result-risk"

    st.markdown(
        f"""
        <div class="{css_class}">
            <h4 style="margin-bottom: 8px;">{title_text}</h4>
            <p style="margin-bottom: 0;">{description_text}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if prediction < 0 or prediction > 20:
        st.warning(
            "The raw prediction is outside the official grade "
            "range because Linear Regression is not bounded."
        )

    st.caption(
        "This is a model estimate, not a guaranteed final grade."
    )

    chart_data = pd.DataFrame({
        "Period": ["G1", "G2", "Predicted G3"],
        "Grade": [g1, g2, prediction]
    }).set_index("Period")

    st.bar_chart(chart_data)
    st.subheader("📈 How to Improve the Final Grade")

    st.caption("General study guidance based on your inputs, not causal effects estimated by the model.")
    for tip in tips:
        st.markdown(f"""
        <div class="tip-box">
            {tip}
        </div>
        """, unsafe_allow_html=True)

    with st.expander("View model input data"):
        st.dataframe(input_data.T)


# 7. Model information
st.divider()

with st.expander("ℹ️ About the Model"):

    st.markdown("""
    **Algorithm:** Linear Regression

    **Dataset:** Student Performance — Portuguese language

    **Dataset size:** 649 students

    **Training / Testing split:** 80% / 20%

    **Input features:** 33

    **Preprocessing:**
    - StandardScaler for numerical features
    - OneHotEncoder for categorical features

    **Feature engineering:**
    - grade_change_magnitude = |G2 - G1|

    **Strength:**

    The model achieves strong predictive performance
    on the project's held-out test dataset.

    **Limitation:**

    The model depends heavily on G1 and G2.
    Therefore, it is less suitable for early prediction
    before these grades are available.

    The model was trained on a specific student population,
    so its performance may differ for other schools.
    """)
st.markdown("""
<div class="tip-box">
    <b>💬 Motivation:</b> Success is not only about talent — it is also about consistency,
    discipline, and effort. Even small improvements in study habits can lead to better results.
</div>
""", unsafe_allow_html=True)
st.caption(
    "Developed by Group 33 | Introduction to Machine Learning"
)