from pathlib import Path
from types import SimpleNamespace

import pytest

from dual_gpu_setup.brilliance import BrillianceProcess
from dual_gpu_setup.config import ModelConfig


@pytest.mark.parametrize(("spec_type", "depth", "hybrid"), [("draft-dflash", "auto", "on"), ("", "0", "off")])
def test_brilliance_dft_modes_keep_the_same_target_settings(tmp_path, spec_type, depth, hybrid):
    model_path = tmp_path / "model with space.rad"
    process = BrillianceProcess(config=SimpleNamespace(), backend="brilliance", device="ROCm@0000:03:00.0",
                               port=8081, model=ModelConfig("qwen4-rad", str(model_path), spec_type=spec_type),
                               model_path=model_path, ctx_size=65_536, run_dir=Path(tmp_path))
    settings = process._settings()
    assert f'    model: "{model_path.as_posix()}"\n' in settings
    assert "  host: 127.0.0.1\n" in settings
    assert "    max-model-len: 65536\n" in settings
    assert "    ngram-placement: ram\n" in settings
    assert f"    num-speculative-tokens: {depth}\n" in settings
    assert f"    draft-hybrid: {hybrid}\n" in settings
