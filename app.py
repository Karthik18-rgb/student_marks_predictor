import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

model = joblib.load("model/student_marks_model.pkl")
data = pd.read_csv("data/student_scores.csv")

st.set_page_config(page_title="Student Marks Predictor", layout="centered")

st.title("📘 Student Marks Prediction App")
st.write("Predict student marks based on study hours using Machine Learning.")

st.divider()

hours = st.slider(
    "📚 Select Hours Studied per Day",
    min_value=0.0,
    max_value=12.0,
    step=0.5
)

prediction = None  

if st.button("Predict Marks"):
    prediction = model.predict(np.array([[hours]]))[0]
    st.success(f"🎯 Predicted Marks: *{prediction:.2f} / 100*")

st.divider()

st.subheader("📊 Data Insights & Visualizations")
st.write("### 📈 Study Hours vs Marks")

fig, ax = plt.subplots()

sns.scatterplot(
    data=data,
    x="Hours_Studied",
    y="Marks",
    ax=ax,
    label="Actual Data"
)


x_range = np.linspace(0, 12, 100)
y_pred = model.predict(x_range.reshape(-1, 1))
ax.plot(x_range, y_pred, color="red", label="Regression Line")


if prediction is not None:
    ax.scatter(hours, prediction, color="green", s=100, label="Your Input")

ax.set_xlabel("Hours Studied")
ax.set_ylabel("Marks")
ax.legend()

st.pyplot(fig)


st.write("### 📊 Distribution of Study Hours & Marks")

fig2, axs = plt.subplots(1, 2, figsize=(10, 4))

sns.histplot(data["Hours_Studied"], kde=True, ax=axs[0])
axs[0].set_title("Study Hours Distribution")

sns.histplot(data["Marks"], kde=True, ax=axs[1])
axs[1].set_title("Marks Distribution")

st.pyplot(fig2)

st.divider()
st.caption("Built by Karthik | Student Marks Prediction ML App 🚀")