"""Interface de démonstration : streamlit run app/streamlit_app.py (nécessite ANTHROPIC_API_KEY)."""
import streamlit as st

from ragdbt.llm import AnthropicClient
from ragdbt.pipeline import RagPipeline

st.set_page_config(page_title="Assistant documentation dbt Stripe", layout="wide")
st.title("Assistant de documentation dbt")
st.caption("Réponses tirées uniquement de la documentation du package open source fivetran/dbt_stripe, avec leurs sources.")


@st.cache_resource
def pipeline():
    return RagPipeline.from_disk(llm=AnthropicClient(), mode="bm25", log_path="logs/streamlit.jsonl")


examples = ["Que représente une ligne de stripe__daily_overview ?",
            "Quelle différence entre month_contract_mrr et month_billed_mrr ?",
            "Quels modèles utilisent directement stripe__balance_transactions ?"]
question = st.text_input("Votre question", placeholder=examples[0])
cols = st.columns(len(examples))
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        question = ex

if question:
    with st.spinner("Recherche et rédaction de la réponse…"):
        res = pipeline().ask(question)
    st.markdown(res.answer.text)
    if not res.answer.grounded:
        st.warning("Réponse sans citation valide : à vérifier.")
    st.caption(f"{res.latency_ms} ms · requête de recherche : {res.search_query or question}")
    st.subheader("Sources")
    for i, s in enumerate(res.sources, 1):
        cited = "citée" if s["id"] in res.answer.citations else "non citée"
        with st.expander(f"[S{i}] {s['title']} ({s['kind']}, {cited})"):
            st.write(s["text"])
            st.caption(s["path"])
