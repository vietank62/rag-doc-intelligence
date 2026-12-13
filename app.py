"""Giao diện Streamlit. Chạy: streamlit run app.py"""

import streamlit as st

st.title("RAG Document Intelligence")
question = st.text_input("Đặt câu hỏi về tài liệu")
if question:
    st.info("Pipeline chưa được triển khai.")
