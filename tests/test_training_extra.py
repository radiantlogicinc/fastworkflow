"""The optional ``training`` extra (bd fix-4njd.3): scikit-learn left the core install, so training commands say what is
missing, and a core runtime that meets a fine-tuned layout's pickled label encoder names the extra instead of failing on
a bare import. Real modules; the absence of a package is simulated by hiding it from the import system."""
from __future__ import annotations

import importlib.util
import pickle
import sys

import pytest

from fastworkflow.utils import extras


def _hide(monkeypatch, *modules):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name.split(".")[0] in modules else real(name, *a, **k))


def test_nothing_is_missing_in_a_dev_install():
    assert extras.missing_training_packages() == []
    assert extras.missing_training_packages(include_optional=True) == []


def test_a_missing_required_package_is_named_by_its_distribution(monkeypatch):
    _hide(monkeypatch, "sklearn")
    assert extras.missing_training_packages() == ["scikit-learn"]
    message = extras.training_extra_message("fastworkflow train", ["scikit-learn"])
    assert message.startswith("fastworkflow train needs the optional 'training' extra, which is not installed "
                              "(missing: scikit-learn).")
    assert 'pip install "fastworkflow[training]"' in message and "uv sync --extra training" in message


def test_datasets_is_optional_for_train_and_required_for_the_chat_page(monkeypatch):
    from fastworkflow.run_chatbot import launcher

    _hide(monkeypatch, "datasets")
    assert extras.missing_training_packages() == []                  # train still runs, seeds only
    assert extras.missing_training_packages(include_optional=True) == ["datasets"]
    assert launcher.missing_training_package() is True


def test_importing_the_router_imports_no_torch_transformers_or_sklearn():
    import subprocess

    code = ("import sys, fastworkflow.intent.router as r; "
            "print(sorted(m for m in ('torch', 'transformers', 'sklearn') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_a_label_encoder_that_needs_sklearn_names_the_extra(tmp_path, monkeypatch):
    from sklearn.preprocessing import LabelEncoder

    from fastworkflow.intent import router

    path = tmp_path / "label_encoder.pkl"
    path.write_bytes(pickle.dumps(LabelEncoder().fit(["a", "b"])))
    real_load = pickle.load

    def load_without_sklearn(handle, *args, **kwargs):
        raise ModuleNotFoundError("No module named 'sklearn'", name="sklearn")

    monkeypatch.setattr(router.pickle, "load", load_without_sklearn)
    with pytest.raises(ModuleNotFoundError, match=r"needs sklearn, from the optional 'training' extra") as error:
        router.get_label_encoder(str(path))
    assert error.value.name == "sklearn"
    monkeypatch.setattr(router.pickle, "load", real_load)
    assert list(router.get_label_encoder(str(path)).classes_) == ["a", "b"]


def test_routing_modules_import_no_training_stack():
    """What a request is answered with (the router, the embedding head and its encoder) imports none of the
    training extra's packages (bd fix-4njd.1)."""
    import subprocess

    code = ("import sys, fastworkflow; fastworkflow.init({}); "
            "import fastworkflow.intent.router, fastworkflow.train.embedding_head, fastworkflow.intent.intent_detector; "
            "print(sorted(m for m in ('torch', 'transformers', 'sklearn', 'scipy', 'datasets') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "[]"


@pytest.mark.parametrize("encoder", ["default", "framework"])
def test_the_shipped_encoders_run_on_onnx_and_match_the_torch_model(encoder):
    """Both shipped encoders publish an ONNX export, so they load in onnxruntime; their vectors are the torch model's
    (same tokens, same pooling and prefix) to within float rounding."""
    import numpy as np

    from fastworkflow.train import embedding_head as eh
    from fastworkflow.train import intent_model_layout as layout

    model_id, revision = ((layout.DEFAULT_ENCODER, None) if encoder == "default"
                          else (layout.FRAMEWORK_ENCODER, layout.FRAMEWORK_ENCODER_REVISION))
    onnx_encoder = eh.SentenceEncoder.get(model_id, revision=revision)
    assert onnx_encoder.backend == eh.BACKEND_ONNX
    texts = ["list my overdue books", "hold on", "yes", "change 2: title=Dune", "",
             "add a note about the SKU_42 order " * 20]
    torch_model = eh._TorchModel(model_id, revision)
    hidden, mask = torch_model.hidden_states([onnx_encoder.prefix + text for text in texts])
    if onnx_encoder.pooling == layout.POOLING_CLS:
        pooled = hidden[:, 0]
    else:
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    reference = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    vectors = onnx_encoder.embed(texts)
    assert vectors.shape == (len(texts), onnx_encoder.dimensions)
    assert np.abs(vectors - reference).max() < 1e-5
