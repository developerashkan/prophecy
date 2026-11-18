"""Persian helpers that run without the side venvs (no torch needed)."""

import importlib.util
from pathlib import Path

from sva.listening import cilla_worker

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bench_fa_asr", ROOT / "scripts" / "bench_fa_asr.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def test_cer_ignores_spelling_variants_and_punctuation():
    # Arabic yeh/kaf, ZWNJ vs none, punctuation and spaces must not count as errors.
    assert bench.cer("می‌تونی یه کم آروم‌تر صحبت کنی؟", "میتونی يه كم آرومتر صحبت کنی") == 0.0


def test_cer_counts_real_errors():
    ref = "کتاب جدید"
    assert 0 < bench.cer(ref, "کتاب جدی") < 0.2
    assert bench.cer(ref, "") == 1.0


def test_cilla_config_points_at_local_files(tmp_path):
    model = tmp_path / "cilla-mini"
    model.mkdir()
    (model / "config.yaml").write_text(
        "weights_path: hf://mehdi-hf/cilla-mini/model.safetensors\n"
        "  tokenizer_path: hf://mehdi-hf/cilla-mini/tokenizer.model\n",
        encoding="utf-8",
    )
    cfg = cilla_worker.local_config(model).read_text(encoding="utf-8")
    assert "hf://" not in cfg
    assert (model.resolve().as_posix() + "/model.safetensors") in cfg
