import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Title
# -------------------------------
st.title("🩺 Disease Prediction App")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("disease_prediction.csv")

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df)

# -------------------------------
# Encoding Target Column
# -------------------------------
le = LabelEncoder()
df["Disease"] = le.fit_transform(df["Disease"])

# -------------------------------
# Features & Target
# -------------------------------
X = df[["Fever", "Cough", "Fatigue", "Body_Ache", "Headache"]]
y = df["Disease"]

# -------------------------------
# Train Model
# -------------------------------
model = DecisionTreeClassifier()
model.fit(X, y)

# -------------------------------
# User Input
# -------------------------------
st.subheader("Enter Symptoms (1 = Yes, 0 = No)")

fever = st.selectbox("Fever", [0, 1])
cough = st.selectbox("Cough", [0, 1])
fatigue = st.selectbox("Fatigue", [0, 1])
body_ache = st.selectbox("Body Ache", [0, 1])
headache = st.selectbox("Headache", [0, 1])

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Disease"):
    input_data = pd.DataFrame([[fever, cough, fatigue, body_ache, headache]],
                              columns=X.columns)
    
    prediction = model.predict(input_data)
    predicted_disease = le.inverse_transform(prediction)

    st.success(f"Predicted Disease: {predicted_disease[0]}")


    # -------------------------------
# Background Image (Online)
# -------------------------------
def add_bg():
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("https://kajabi-storefronts-production.kajabi-cdn.com/kajabi-storefronts-production/file-uploads/blogs/22606/images/a04bb60-5ec7-be08-2f28-28f5b485077_DALL_E_2024-05-29_21.17.41_-_Create_an_image_sized_1280x720_pixels_with_no_text_or_words_illustrating_an_interactive_LLM-supported_prediction_session_for_diabetes._The_visual_sh.webp");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg()