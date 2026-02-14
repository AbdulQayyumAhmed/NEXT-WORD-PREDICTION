import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.title("🧠 Next Word Prediction App")
st.write("Enter a sentence and get the next predicted word!")

user_input = st.text_input("Enter Text:")

if st.button("Predict"):
    if user_input.strip() != "":
        response = requests.post(API_URL, json={"text": user_input})
        
        if response.status_code == 200:
            result = response.json()
            st.success(f"Predicted Next Word: {result['predicted_word']}")
        else:
            st.error("API Error")
