import streamlit as st
import pickle
import re
import string


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()


with open("model.pkl", "rb") as f:
    model =  pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    cv = pickle.load(f)


st.set_page_config(page_title="Spam message Detector", page_icon="📩")

st.title("Spam Message Detector")
st.write("Paste a message below to check whether it is a spam message or not")

message = st.text_area(
    "Paste your message:",
    height=120,
    placeholder="e.g. Congratulations! You won a free iPhone. Click now!"
)

if st.button("Check Spam"):
    THRESHOLD = 0.3
    if message.strip() == "":
        st.warning("Please enter a message first!")
    else:
        vec = cv.transform([clean_text(message)])
        spam_prob = model.predict_proba(vec)[0][1]

        if spam_prob >= THRESHOLD:
            st.error(f"This is a spam: confidence {spam_prob:.2%}")
        else:
            st.success(f"This is not a spam message: confidence {1- spam_prob:.2%}")