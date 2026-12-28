from llama_index.core.postprocessor.types import BaseNodePostprocessor

import llama_index.postprocessor.tamis as pkg
from llama_index.postprocessor.tamis import TamisPostprocessor


def test_all_imports():
    assert sorted(pkg.__all__) == sorted(["TamisPostprocessor", "__version__"])


def test_types():
    assert issubclass(TamisPostprocessor, BaseNodePostprocessor)
    assert TamisPostprocessor.class_name() == "TamisPostprocessor"
