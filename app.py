import streamlit as st
st.set_page_config(
    page_title="Spam Detection System",
    layout="wide"
)
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import os

st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    h1, h2, h3 {
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# Helpers
# =========================
def load_or_stop(path):
    if not os.path.exists(path):
        st.error(f"Missing file: {path}")
        st.stop()
    return joblib.load(path)

# =========================
# Load models & data
# =========================
tfidf = load_or_stop("tfidf.pkl")

models = {
    "Linear SVM": load_or_stop("linear_svm.pkl"),
    "XGBoost": load_or_stop("xgb.pkl"),
    "Random Forest": load_or_stop("rf.pkl"),
    "Extra Trees": load_or_stop("et.pkl"),
    "AdaBoost": load_or_stop("ada.pkl"),
}

# accuracies من شغلك
accuracies = {
    "Linear SVM": 0.9776,
    "XGBoost": 0.9731,
    "Random Forest": 0.9713,
    "Extra Trees": 0.9713,
    "AdaBoost": 0.9650,
}

# Test data (لـ CM و Metrics)
X_test = load_or_stop("X_test.pkl")
y_test = load_or_stop("y_test.pkl")

# =========================
# UI Config
# =========================

st.title("📩 Spam Detection System")

st.markdown("""
### NLP Project
- 10 Models evaluated  
- Top 5 selected  
- Final Decision: **Linear SVM**
""")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Prediction",
    "📊 Accuracy",
    "📈 Confusion Matrix",
    "📋 Metrics"
])

# =========================
# TAB 1: Prediction
# =========================
with tab1:
    st.subheader("Enter a text (message or email) to check if it's SPAM or HAM")

    st.info("Example: click here to win a free iPhone!")

    user_input = st.text_area("Message:")

    if st.button("Predict"):
        if user_input.strip() == "":
            st.warning("Please enter a message")
        else:
            X_input = tfidf.transform([user_input])

            st.subheader("Model Predictions")

            cols = st.columns(len(models))

            for i, (name, model) in enumerate(models.items()):
                pred = model.predict(X_input)[0]

                if pred == 1:
                    cols[i].error(f"{name}\n : SPAM 🚨")
                else:
                    cols[i].success(f"{name}\n : HAM ✅")

                # Confidence لو متاح
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(X_input)[0][1]
                    cols[i].write(f"{prob:.2f}")

            # =========================
            # FINAL RESULT = Linear SVM
            # =========================
            final_pred = models["Linear SVM"].predict(X_input)[0]

            st.subheader("Final Decision")

            if final_pred == 1:
                st.error("🚨 FINAL RESULT: SPAM")
            else:
                st.success("✅ FINAL RESULT: HAM")

# =========================
# TAB 2: Accuracy Chart
# =========================
with tab2:
    st.subheader("📊 Model Accuracy Comparison")

    names = list(accuracies.keys())
    values = list(accuracies.values())

    fig, ax = plt.subplots()

    bars = ax.bar(names, values)

    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.90, 1.0)  # مهم جدًا عشان يبان الفرق
    ax.set_title("Model Performance Comparison")

    ax.tick_params(axis='x', rotation=30)

    # 👇 كتابة القيم فوق الأعمدة
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2,
            height + 0.002,
            f"{height:.3f}",
            ha='center',
            fontsize=9
        )

    st.pyplot(fig)
# =========================
# TAB 3: Confusion Matrix
# =========================
with tab3:
    st.subheader("Confusion Matrix")

    model_choice = st.selectbox("Select Model", list(models.keys()))

    model = models[model_choice]
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    fig2 = plt.figure()
    plt.imshow(cm)
    plt.title(model_choice)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    st.pyplot(fig2)

# =========================
# TAB 4: Metrics
# =========================
with tab4:
    st.subheader("📋 Detailed Model Metrics")

    model_choice = st.selectbox("Select Model", list(models.keys()), key="metrics")

    model = models[model_choice]
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)

    precision = report["1"]["precision"]
    recall = report["1"]["recall"]
    f1 = report["1"]["f1-score"]

    metrics_names = ["Precision", "Recall", "F1-score"]
    metrics_values = [precision, recall, f1]

    fig, ax = plt.subplots()

    bars = ax.bar(metrics_names, metrics_values)

    ax.set_ylim(0, 1)
    ax.set_title(f"{model_choice} - Spam Class Metrics")

    # ألوان مختلفة لكل bar (اختياري بصريًا)
    for i, bar in enumerate(bars):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.01,
            f"{metrics_values[i]:.2f}",
            ha='center'
        )

    st.pyplot(fig)

    # 👇 إضافة تفسير بسيط
    st.info(f"""
    Precision: {precision:.2f} → How many predicted spam are correct  
    Recall: {recall:.2f} → How many actual spam detected  
    F1-score: {f1:.2f} → Balance between both
    """)