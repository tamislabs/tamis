"""Slow tests with the real weights: the downloaded model is the evaluated one, and it behaves as evaluated.

Skipped unless TAMIS_TEST_MODEL names the model (a Hugging Face id or a local folder). Runs on CPU.

    TAMIS_TEST_MODEL=tamislabs/tamis pytest tests/test_real_model.py -q
"""
import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from tamis import Tamis

MODEL = os.environ.get("TAMIS_TEST_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="set TAMIS_TEST_MODEL to run the real-weights tests")

# model.safetensors as evaluated (the released model, saved in fp32)
WEIGHTS_SHA256 = "649d25ccff44654f275b8a97d156f13935731087970643c58b4d48da48725ad2"

# Mean of each channel over each passage of examples/sample_docs.py, from the evaluated weights on CPU (2026-12-24).
REF_SENTENCE = [-3.202, 1.36, -8.215, -8.513, -6.453, -7.721, -9.353, -9.066]
REF_WORD = [-8.201, -5.52, -12.185, -12.124, -11.775, -11.894, -12.563, -12.708]


def sample():
    spec = importlib.util.spec_from_file_location(
        "sample_docs", Path(__file__).resolve().parents[1] / "examples" / "sample_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.QUESTION, mod.DOCS


@pytest.fixture(scope="module")
def tamis():
    return Tamis(MODEL, device="cpu")


def weights_file():
    if os.path.isdir(MODEL):
        return os.path.join(MODEL, "model.safetensors")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(MODEL, "model.safetensors")


def test_weights_are_the_evaluated_ones():
    h = hashlib.sha256()
    with open(weights_file(), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    assert h.hexdigest() == WEIGHTS_SHA256


def test_scores_match_the_reference(tamis):
    question, docs = sample()
    sent, word = tamis.encoder.channels(question, [d["text"] for d in docs])
    mean = lambda xs: [float(np.nanmean(x.astype("float32"))) for x in xs]  # noqa: E731
    np.testing.assert_allclose(mean(sent), REF_SENTENCE, atol=0.05)
    np.testing.assert_allclose(mean(word), REF_WORD, atol=0.05)


def test_compress_keeps_the_answer_verbatim(tamis):
    question, docs = sample()
    out = tamis.compress(question, docs, ratio=5)
    assert out.skipped is None
    assert "Annual plans can be refunded in full within 30 days of purchase or renewal." in out.text
    assert out.kept_tokens <= out.full_tokens / 5 * 1.02
    assert out.kept_tokens >= out.full_tokens / 5 * 0.8
    for i, s, e in out.spans:
        if s >= 0:
            assert docs[i]["text"][s:e] in out.passages[i]
