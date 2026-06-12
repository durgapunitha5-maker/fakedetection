import streamlit as st
import os

st.title("📜 Prediction History")

if os.path.exists("history_log.txt"):
    with open("history_log.txt", "r") as f:
        lines = f.readlines()
    if lines:
        st.table({"Recent Predictions": [l.strip() for l in lines[-10:]]})
    else:
        st.info("No history available yet.")
else:
    st.info("No history file found. Run some tests first!")


