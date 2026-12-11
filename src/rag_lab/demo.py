"""CPU inference and bounded search for the public Cinderella playground."""

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from threading import BoundedSemaphore
from time import monotonic

import ctranslate2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .config import DEFAULTS
from .context_builder import build_context
from .models import Chunk, SearchResult
from .pipeline import load_retriever
from .vector_store import METRICS

DEMO_DIR = DEFAULTS.artifacts_dir / "demo"
MODELS_DIR = DEMO_DIR / "models"
PROFILES = {
    "Characters · 500 / 100": ("characters", 500, 100),
    "Words · 70 / 15": ("words", 70, 15),
    "Sentences · 4 / 1": ("sentences", 4, 1),
}
TOP_K = (1, 3, 5)
MAX_QUESTION_LENGTH = 240
MAX_PROMPT_TOKENS = 448
MAX_ANSWER_TOKENS = 32
SEARCH_INTERVAL = 2.0
log = logging.getLogger(__name__)


def index_dir(profile: str, metric: str) -> Path:
    strategy, _, _ = PROFILES[profile]
    if metric not in METRICS:
        raise ValueError("Unknown similarity metric.")
    return DEMO_DIR / "indexes" / strategy / metric


class MiniLM:
    """Run the int8 MiniLM export with the model's masked mean pooling."""

    dimension = 384

    def __init__(self, path: Path):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def _encode(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer.encode_batch(texts)
        mask = np.asarray([item.attention_mask for item in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([item.ids for item in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([item.type_ids for item in tokens], dtype=np.int64),
        }
        hidden_states = self.session.run(None, inputs)[0]
        pooled = (hidden_states * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return pooled.astype(np.float32)

    def embed_documents(self, chunks: list[Chunk]) -> np.ndarray:
        if not chunks:
            return np.empty((0, self.dimension), dtype=np.float32)
        batches = (
            self._encode([chunk.text for chunk in chunks[start:start + 8]])
            for start in range(0, len(chunks), 8)
        )
        return np.concatenate(list(batches))

    def embed_query(self, question: str) -> np.ndarray:
        return self._encode([question])[0]


@dataclass(frozen=True)
class Answer:
    text: str
    chunk_id: int


def normalized_words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def source_for(answer: str, passages: list[SearchResult]) -> int | None:
    words = normalized_words(answer)
    if words:
        for passage in passages:
            if f" {words} " in f" {normalized_words(passage.text)} ":
                return passage.chunk_id
    return None


class FlanT5:
    """Decode a short answer with the bundled FLAN-T5 checkpoint."""

    def __init__(self, path: Path):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.model = ctranslate2.Translator(
            str(path), device="cpu", compute_type="int8", inter_threads=1, intra_threads=1
        )

    def answer(self, question: str, results: list[SearchResult]) -> tuple[Answer | None, str]:
        prefix = "Answer the question with a short phrase from the story.\n\nStory:\n"
        suffix = f"\n\nQuestion: {question}\nAnswer:"
        passages = []
        for result in results:
            candidate_context = build_context([*passages, result])
            tokens = self.tokenizer.encode(f"{prefix}{candidate_context}{suffix}")
            if len(tokens.ids) > MAX_PROMPT_TOKENS:
                break
            passages.append(result)
        context = build_context(passages)
        if not context:
            return None, context

        tokens = self.tokenizer.encode(f"{prefix}{context}{suffix}")
        [translation] = self.model.translate_batch(
            [tokens.tokens], beam_size=1, max_decoding_length=MAX_ANSWER_TOKENS
        )
        text = self.tokenizer.decode(
            [self.tokenizer.token_to_id(token) for token in translation.hypotheses[0]]
        ).strip()
        chunk_id = source_for(text, passages)
        return (Answer(text, chunk_id) if chunk_id is not None else None), context


@dataclass(frozen=True)
class Search:
    results: list[SearchResult]
    answer: Answer | None
    context: str
    config: dict
    query_norm: float
    generation_failed: bool = False


class DemoBusy(RuntimeError):
    """The public CPU worker is occupied or cooling down."""


class Demo:
    def __init__(self):
        self.embedder = MiniLM(MODELS_DIR / "minilm")
        self.generator = None
        self._slot = BoundedSemaphore(1)
        self._last_started = float("-inf")

    def search(self, question: str, profile: str, metric: str, top_k: int) -> Search:
        question = question.strip()
        if not question or len(question) > MAX_QUESTION_LENGTH:
            raise ValueError(f"Enter a question of 1 to {MAX_QUESTION_LENGTH} characters.")
        if top_k not in TOP_K:
            raise ValueError("Choose one of the supported retrieval depths.")
        artifacts = index_dir(profile, metric)

        if not self._slot.acquire(blocking=False):
            raise DemoBusy("Another search is running. Try again in a moment.")
        try:
            now = monotonic()
            if now - self._last_started < SEARCH_INTERVAL:
                raise DemoBusy("Wait a couple of seconds before searching again.")
            self._last_started = now
            retriever, config = load_retriever(artifacts, embedder=self.embedder)
            results = retriever.retrieve(question, top_k)
            norm = float(np.linalg.norm(retriever.last_query_vector))
            try:
                if self.generator is None:
                    self.generator = FlanT5(MODELS_DIR / "flan")
                answer, context = self.generator.answer(question, results)
            except (RuntimeError, ValueError, OSError):
                log.exception("Local answer generation failed")
                return Search(results, None, "", config, norm, generation_failed=True)
            return Search(results, answer, context, config, norm)
        finally:
            self._slot.release()
