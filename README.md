# Cinderella RAG

**[Try the live demo](https://cinderella-rag.onrender.com/)** · No account or API key required. The free host may take about a minute to wake.

Ask a question about a public-domain telling of Cinderella, then see the passages the app found and the source behind its answer. The familiar story makes it easy to spot when a search misses the relevant text or when the answer model misreads it. The same debugging technique applies to assistants that answer from manuals, help articles, or internal documentation.

[![Cinderella RAG live demo answering a question about the ball, with ranked story passages and a supporting chunk](docs/cinderella-rag.webp)](https://cinderella-rag.onrender.com/)

## Try it

1. Open the demo and select **Search the story** to try the prefilled question, *Who fell in love with Cinderella at the ball?*
2. Check the **Generated answer** and its chunk number. Open **Retrieved passages** to see the source text, ranking, and scores.
3. Ask *What would happen to the coach after midnight?* Then change **Chunking profile**, **Similarity metric**, or **Passages to retrieve** and run the same question again. Open **Inspect the model context and index** to see which text the answer model received.

The demo searches one English story. If a response fails the passage check, the app displays the retrieved evidence and reports that it found no passage-backed answer.

## Engineering

**Stack** · Python, Streamlit, FAISS, MiniLM with ONNX Runtime, and FLAN-T5 Small with CTranslate2.

```mermaid
flowchart LR
    subgraph Build["Build time"]
        Story["Cinderella story"] --> Chunks["Clean and chunk"]
        Chunks --> Embed["MiniLM document embeddings"]
        Embed --> Index[("FAISS indexes + chunk metadata")]
    end
    subgraph Runtime["Search time"]
        Browser["Streamlit browser"] --> Query["MiniLM question embedding"]
        Query --> Retrieve["Rank passages with FAISS"]
        Retrieve --> Context["Assemble bounded context"]
        Context --> Generate["Decode with FLAN-T5 Small"]
        Generate --> Check["Match answer to source chunk"]
        Retrieve --> UI["Answer, passages and diagnostics"]
        Check --> UI
    end
    Index --> Retrieve
```

- **Ingestion and indexing.** The build cleans the bundled [public-domain story](data/raw/cinderella.txt), splits it into overlapping character, word, or sentence windows, and creates 384-dimensional embeddings through masked mean pooling. FAISS stores flat indexes for exact search. Each index travels with its text, chunk IDs, and configuration.
- **Retrieval and scoring.** The app embeds each question with the same MiniLM model used for the selected index. Cosine uses normalized inner product, dot product uses raw inner product, and squared L2 ranks smaller distances first. Changing top-k changes how many passages are returned. Changing the chunking profile or metric selects a different prebuilt index.
- **Generation and provenance.** Streamlit calls the Python pipeline directly over its server session. The served app has a single question form and no separate REST API. FLAN-T5 Small decodes from ranked passages that fit its prompt budget. The app displays an answer only if its words match a contiguous phrase in one of those passages, ignoring case and punctuation. A passage match verifies where the phrase came from. Correctness still depends on retrieval and generation.
- **Serving and reliability.** Model files are pinned by revision and checksum. The build packages them with read-only search artifacts, and the server reuses the CPU models across sessions. One search runs at a time, with a two-second minimum between starts, a 240-character question limit, a 448-token prompt budget, and a 32-token decoding limit. The UI reports busy and empty-input states and keeps retrieval visible when generation fails. The public app needs no inference credentials and makes no metered AI calls.
- **Trade-offs.** A tiny corpus makes exact search simple to inspect. Fixed profiles keep public sessions from changing shared data and let the demo skip re-indexing at request time. Quantized CPU models fit a free instance, with limited generation quality and capacity. Render Free idles after 15 minutes and shares its monthly allowance across the workspace.

Core code lives in [the pipeline](src/rag_lab/pipeline.py), [the FAISS store](src/rag_lab/vector_store.py), and [the hosted inference path](src/rag_lab/demo.py).

## Run locally

Use Python 3.12 or later in a virtual environment. The CLI and configurable Streamlit lab use Sentence Transformers and download the embedding model on first use.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m rag_lab.cli index
python -m rag_lab.cli search "Who fell in love with Cinderella at the ball?" --top-k 3
streamlit run streamlit_app.py
pytest
```

In the local lab, change chunking, model, or metric and rebuild before querying. To try optional OpenAI-compatible generation with your own provider, copy [.env.example](.env.example) to a git-ignored `.env`, set `OPENAI_API_KEY` and the provider settings, then use `python -m rag_lab.cli ask` or the local **Generation enabled** checkbox. Provider charges depend on your account.

To reproduce the public app, use a separate Python 3.12 environment on Linux x86-64 with AVX2. The build downloads the checksummed CPU weights and generates the indexes.

```bash
bash scripts/build_demo.sh
bash scripts/start_demo.sh
```

Render runs those commands with Python 3.12.14 and supplies `PORT`. The same app listens on port 8501 locally.
