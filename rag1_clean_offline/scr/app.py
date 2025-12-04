import streamlit as st
from genie_api import ask_genie
from rag_catalog import ask_catalog
from rag_description import ask_description

# ==========================================================
# STREAMLIT UI
# ==========================================================
st.set_page_config(page_title="DAISY: Databricks AI Assistant", layout="wide")
st.title("DAISY: Databricks AI Assistant")

mode = st.radio(
    "🔎 Scegli il motore AI:",
    ["Genie SQL", "Metadata RAG", "Table Description RAG"]
)

query = st.text_input("💬 Fai una domanda sul tuo data lakehouse...")

if st.button("Send") and query.strip():
    st.subheader("📥 Risposta")

    if mode == "Metadata RAG":
        st.write(ask_catalog(query))

    elif mode == "Table Description RAG":
        st.write(ask_description(query))

    else:
        genie = ask_genie([{"role": "user", "content": query}])
        st.json(genie)

        if "query" in genie.get("query", {}):
            st.code(genie["query"]["query"], language="sql")
