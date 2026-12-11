"""Fetch pinned model files and build the immutable indexes for the hosted app."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from time import sleep
from urllib.error import URLError
from urllib.request import urlopen

from rag_lab.demo import MODELS_DIR, PROFILES, MiniLM, index_dir
from rag_lab.pipeline import build_index
from rag_lab.vector_store import METRICS

HUB = "https://huggingface.co"
MINILM = "sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FLAN = "jncraton/flan-t5-small-ct2-int8/resolve/256db4b819053ebc37f25fb9ae99e9e4fd6a0a0d"
MODEL_FILES = {
    "minilm/model.onnx": (
        f"{MINILM}/onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    ),
    "minilm/tokenizer.json": (
        f"{MINILM}/tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    "flan/model.bin": (
        f"{FLAN}/model.bin",
        "69d63e83cdff509c0db7c6eeae98036b0a7e6a4d0cdbdf303b89d3a8d7f53559",
    ),
    "flan/config.json": (
        f"{FLAN}/config.json",
        "1acf803528cc435cc197196c23ba87b664039f8090566b43ac2b09aa741da628",
    ),
    "flan/shared_vocabulary.json": (
        f"{FLAN}/shared_vocabulary.json",
        "2410c4e49b50c4d7ea09e7555f86c3a40dd39d9f4cc922cf32e7a2a0597d85cb",
    ),
    "flan/tokenizer.json": (
        f"{FLAN}/tokenizer.json",
        "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    ),
}


def has_digest(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == expected


def download(path: Path, source: str, digest: str) -> None:
    if has_digest(path, digest):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".part")
    print(f"Downloading {path.parent.name}/{path.name}", flush=True)
    for attempt in range(3):
        try:
            with urlopen(f"{HUB}/{source}", timeout=60) as response, staging.open("wb") as output:
                copyfileobj(response, output, length=1024 * 1024)
            if not has_digest(staging, digest):
                raise ValueError(f"Checksum mismatch for {path.name}.")
            staging.replace(path)
            return
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)
        finally:
            staging.unlink(missing_ok=True)


def main() -> None:
    for dest, (source, digest) in MODEL_FILES.items():
        download(MODELS_DIR / dest, source, digest)
    embedder = MiniLM(MODELS_DIR / "minilm")
    for profile, (strategy, size, overlap) in PROFILES.items():
        for metric in METRICS:
            config = build_index(
                strategy, size, overlap, metric=metric,
                artifacts_dir=index_dir(profile, metric), embedder=embedder,
            )
            print(f"{profile} · {metric} · {config['number_of_chunks']} chunks", flush=True)


if __name__ == "__main__":
    main()
