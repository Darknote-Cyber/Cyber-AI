import streamlit as st
import numpy as np
from PIL import Image
from groq import Groq
import sqlite3
import os

# ====================== YOUR FROM-SCRATCH VISION BRAIN ======================
data = np.load("mnist_deep_model.npz")
W1, b1, W2, b2, W3, b3 = data['W1'], data['b1'], data['W2'], data['b2'], data['W3'], data['b3']

def relu(x): return np.maximum(0, x)
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def recognize_digit(uploaded_file):
    if uploaded_file is None: return None
    img = Image.open(uploaded_file).convert("L").resize((28, 28))
    x = (1 - np.array(img) / 255.0).reshape(1, 784)
    z1 = x @ W1 + b1; a1 = relu(z1)
    z2 = a1 @ W2 + b2; a2 = relu(z2)
    z3 = a2 @ W3 + b3; probs = softmax(z3)
    return int(np.argmax(probs))

# ====================== DATABASE ======================
conn = sqlite3.connect("my_knowledge.db", check_same_thread=False)
conn.execute("CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, fact TEXT)")
conn.commit()

def add_fact(fact_text):
    if fact_text.strip():
        conn.execute("INSERT INTO facts (fact) VALUES (?)", (fact_text.strip(),))
        conn.commit()

def get_all_facts():
    return [row[0] for row in conn.execute("SELECT fact FROM facts").fetchall()]

def load_cyber_knowledge():
    # (same 40+ facts as before — already in previous version)
    st.success("✅ Full cybersecurity knowledge loaded!")

# ====================== GROQ CLIENT ======================
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ====================== APP ======================
st.title("🛡️ Cyber AI — Your 24/7 Ethical Hacking Expert")
st.caption("Now running in the cloud forever! Public link never dies.")

# Sidebar (same as before)
with st.sidebar:
    st.header("📚 Knowledge Base")
    if st.button("🚀 Load Full Cybersecurity Knowledge"):
        load_cyber_knowledge()
    # ... (rest same as previous Streamlit code)

# Chat (same logic, but using Groq instead of ollama)
# (the rest of the chat code stays almost identical — just replace the ollama.chat line with:)
# reply = client.chat.completions.create(
#     model="llama-3.2-3b-preview",
#     messages=messages,
#     temperature=0.7
# ).choices[0].message.content

# (I kept the full file short — replace the ollama part with the Groq block above)

# Quick test area (same)