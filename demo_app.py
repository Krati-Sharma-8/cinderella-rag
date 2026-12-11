"""Public Streamlit entry point. The full configurable lab is in streamlit_app.py."""

import logging

import streamlit as st

from rag_lab.demo import MAX_QUESTION_LENGTH, PROFILES, TOP_K, Demo, DemoBusy

log = logging.getLogger(__name__)
METRIC_LABELS = {"cosine": "Cosine", "dot_product": "Dot product", "l2": "Squared L2"}
EXAMPLE = "Who fell in love with Cinderella at the ball?"

st.set_page_config(page_title="Cinderella RAG", layout="wide")
st.html("""
<style>
    .stMainBlockContainer { max-width: 74rem; padding-top: 3rem; }
    @media (max-width: 640px) { .stMainBlockContainer { padding-top: 3.5rem; } }
</style>
""")
st.title("Cinderella RAG")
st.markdown("Ask a question about Cinderella and trace the answer back to the story.")


@st.cache_resource(show_spinner=False)
def load_demo():
    return Demo()


with st.form("story_search", border=False):
    question = st.text_input("Question about the story", EXAMPLE, max_chars=MAX_QUESTION_LENGTH)
    chunk_column, metric_column, depth_column = st.columns([2, 2, 1])
    with chunk_column:
        profile = st.selectbox(
            "Chunking profile", list(PROFILES),
            help="Window size / overlap in characters, words, or sentences.",
        )
    with metric_column:
        metric = st.selectbox("Similarity metric", list(METRIC_LABELS), format_func=METRIC_LABELS.get)
    with depth_column:
        top_k = st.selectbox("Passages to retrieve", TOP_K, index=1)
    submitted = st.form_submit_button("Search the story", type="primary")

if submitted:
    st.session_state.pop("search", None)
    if not question.strip():
        st.warning("Enter a question about Cinderella.")
    else:
        try:
            with st.spinner("Finding passages and generating a short answer…"):
                result = load_demo().search(question, profile, metric, top_k)
            st.session_state.search = result
        except DemoBusy as error:
            st.info(str(error))
        except Exception:
            log.exception("Story search failed")
            st.error("Search is temporarily unavailable. Try again in a moment.")

if "search" in st.session_state:
    result = st.session_state.search
    answer_column, passages_column = st.columns([2, 3], gap="medium")
    with answer_column:
        st.subheader("Generated answer")
        with st.container(border=True):
            if result.generation_failed:
                st.markdown("**Generation is temporarily unavailable.**")
                st.caption("The retrieved passages are available for inspection.")
            elif result.answer is None:
                st.markdown("**No passage-backed answer found.**")
                st.caption("Try a question about the story or explore the retrieved passages.")
            else:
                st.markdown(f"**{result.answer.text}**")
                st.caption(f"Supported by chunk {result.answer.chunk_id} · FLAN-T5 Small")
    with passages_column:
        st.subheader("Retrieved passages")
        is_distance = result.config["similarity_metric"] == "l2"
        score_label = "distance" if is_distance else "score"
        for passage in result.results:
            label = f"#{passage.rank} · Chunk {passage.chunk_id} · {score_label} {passage.score:.3f}"
            is_source = result.answer is not None and passage.chunk_id == result.answer.chunk_id
            with st.expander(label, expanded=passage.rank == 1 or is_source):
                st.write(passage.text)
    with st.expander("Inspect the model context and index"):
        if result.context:
            st.text(result.context)
        else:
            st.caption("Model context is unavailable for this search.")
        st.json({
            **result.config,
            "passages_retrieved": len(result.results),
            "query_vector_norm": round(result.query_norm, 6),
        })
