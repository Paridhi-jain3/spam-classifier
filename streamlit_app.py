import streamlit as st
import pickle
import re

# Model load karo
with open('model/model.pkl', 'rb') as f:
    vectorizer, model = pickle.load(f)

# Cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Page design
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📧"
)

# Title
st.title("📧 Spam Message Classifier")
st.write("write a message below and find out if it's SPAM or NORMAL!")

# Text box
message = st.text_area(
    "write your message here...",
    height=150,
    placeholder="e.g. 'Congratulations! You've won a free ticket to Bahamas! Call now!'"
)

# Button
if st.button("🔍 Check"):
    if message.strip():
        # Clean karo
        cleaned = clean_text(message)

        # Predict karo
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        confidence = model.predict_proba(vec)[0].max()

        # Result dikhao
        st.divider()
        if prediction == 1:
            st.error(f"🚨 SPAM  ({confidence*100:.1f}% confident)")
            st.write("⚠️ this message looks suspicious! Be careful!")
        else:
            st.success(f"✅ NORMAL  ({confidence*100:.1f}% confident)")
            st.write("😊 this message looks safe!")
    else:
        st.warning("⚠️ Please write a message to check!")

# Side mein info
st.sidebar.title("📊 Model Info")
st.sidebar.write("**Model:** Naive Bayes")
st.sidebar.write("**Accuracy:** 97.04%")
st.sidebar.write("**Training Data:** 5572 messages")
st.sidebar.write("**Made by:** Paridhi Jain")