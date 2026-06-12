import streamlit as st

st.set_page_config(page_title="Fake Detection Project", layout="wide")

# Minimal clean UI
st.markdown("""
    <h1 style='font-size:36px; font-weight:700; margin-bottom:10px;'>
        Fake Detection Project
    </h1>
    <p style='font-size:16px; color:#555;'>
        Choose a module from the sidebar to begin.
    </p>
""", unsafe_allow_html=True)
