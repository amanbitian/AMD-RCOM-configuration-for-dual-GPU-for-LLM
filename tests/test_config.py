"""Regression coverage for load_config, including the dataclass(slots=True) class-vs-
instance default bug: PolicyConfig.some_field (class access) returns a slot descriptor,
not the real default, so load_config must never use ClassName.attr as a .get() fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from dual_gpu_setup.config import load_config

_MINIMAL_TOML = """
[discovery]
lmstudio_home = "{lmstudio_home}"
models_dir = "{models_dir}"

[[lanes]]
key = "a"
display = "A"
vram_gb = 16
port = 19001

[[lanes]]
key = "b"
display = "B"
vram_gb = 16
port = 19002

[[models]]
name = "test-model"
path = "test.gguf"
"""


def test_loads_with_every_optional_field_omitted(tmp_path: Path):
    """[project] and [policy] are entirely absent, and only a few [discovery]/[[lanes]]/
    [[models]] fields are set -- every default must come from the dataclass, not crash."""
    config_path = tmp_path / "minimal.toml"
    config_path.write_text(
        _MINIMAL_TOML.format(lmstudio_home=tmp_path.as_posix(), models_dir=tmp_path.as_posix()),
        encoding="utf-8",
    )
    config = load_config(config_path)

    assert config.project.name == "dual-gpu"
    assert config.project.host == "127.0.0.1"
    assert config.project.store_chat_history is True
    assert config.policy.reasoning_budget == 0
    assert config.policy.ctx_max == 49152
    assert config.policy.health_poll_seconds == 1.0
    assert config.policy.settle_seconds_after_restart == 2.0
    assert len(config.lanes) == 2
    assert config.models[0].name == "test-model"
    # Speculative-decoding defaults: disabled, with backend-default knobs.
    assert config.models[0].draft_model == ""
    assert config.models[0].spec_type == ""
    assert config.models[0].draft_max == 0
    assert config.models[0].draft_gpu_layers is None


def test_speculative_decoding_fields_parse(tmp_path: Path):
    config_path = tmp_path / "draft.toml"
    config_path.write_text(
        """
[[lanes]]
key = "a"
display = "A"
vram_gb = 32
port = 19001

[[lanes]]
key = "b"
display = "B"
vram_gb = 16
port = 19002

[[models]]
name = "test-model"
path = "test.gguf"
draft_model = "draft.gguf"
spec_type = "draft-simple"
draft_max = 8
draft_min = 2
draft_p_min = 0.9
draft_gpu_layers = 48
""",
        encoding="utf-8",
    )
    model = load_config(config_path).models[0]
    assert model.draft_model.endswith("draft.gguf")
    assert model.spec_type == "draft-simple"
    assert model.draft_max == 8
    assert model.draft_min == 2
    assert model.draft_p_min == 0.9
    assert model.draft_gpu_layers == 48


def test_embedded_mtp_fields_parse_without_external_draft(tmp_path: Path):
    config_path = tmp_path / "mtp.toml"
    config_path.write_text(
        """
[[lanes]]
key = "a"
display = "A"
vram_gb = 32
port = 19001

[[lanes]]
key = "b"
display = "B"
vram_gb = 16
port = 19002

[[models]]
name = "qwen-mtp"
path = "qwen.gguf"
spec_type = "draft-mtp"
draft_max = 2
draft_p_min = 0.1
""",
        encoding="utf-8",
    )
    model = load_config(config_path).models[0]
    assert model.spec_type == "draft-mtp"
    assert model.draft_model == ""
    assert model.draft_max == 2
    assert model.draft_p_min == 0.1


def test_discovery_paths_expand_environment_and_resolve_from_config(tmp_path: Path, monkeypatch):
    runtime_root = tmp_path / "native-runtime"
    monkeypatch.setenv("DGPU_RUNTIME_ROOT", runtime_root.as_posix())
    config_path = tmp_path / "portable.toml"
    config_path.write_text(
        _MINIMAL_TOML.format(lmstudio_home="./lmstudio", models_dir="./models").replace(
            'models_dir = "./models"',
            'models_dir = "./models"\nbackend_server_binaries = { rocm = "$DGPU_RUNTIME_ROOT/llama-server" }',
        ),
        encoding="utf-8",
    )

    discovery = load_config(config_path).discovery

    assert Path(discovery.lmstudio_home) == tmp_path / "lmstudio"
    assert Path(discovery.models_dir) == tmp_path / "models"
    assert Path(discovery.backend_server_binaries["rocm"]) == runtime_root / "llama-server"


def test_wrong_lane_count_rejected(tmp_path: Path):
    """One lane is allowed (start with a single GPU present); none or more than two is rejected."""
    lane = '[[lanes]]\nkey = "{k}"\ndisplay = "{k}"\nvram_gb = 16\nport = {p}\n\n'
    model = '[[models]]\nname = "test-model"\npath = "test.gguf"\n'
    config_path = tmp_path / "lanes.toml"

    def load(count: int):
        config_path.write_text("".join(lane.format(k=f"l{i}", p=19001 + i) for i in range(count)) + model, encoding="utf-8")
        return load_config(config_path)

    assert len(load(1).lanes) == 1 and len(load(2).lanes) == 2
    for bad in (0, 3):
        with pytest.raises(SystemExit):
            load(bad)


def test_pinned_model_to_unknown_lane_rejected(tmp_path: Path):
    config_path = tmp_path / "bad_pin.toml"
    config_path.write_text(
        """
[[lanes]]
key = "a"
display = "A"
vram_gb = 16
port = 19001

[[lanes]]
key = "b"
display = "B"
vram_gb = 16
port = 19002

[[models]]
name = "test-model"
path = "test.gguf"
pin_lane = "nonexistent"
""",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        load_config(config_path)


def test_exchange_dir_is_off_by_default_and_read_from_the_project_section(tmp_path: Path):
    body = _MINIMAL_TOML.format(lmstudio_home=tmp_path.as_posix(), models_dir=tmp_path.as_posix())
    config_path = tmp_path / "minimal.toml"
    config_path.write_text(body, encoding="utf-8")
    assert load_config(config_path).project.exchange_dir == ""
    config_path.write_text('[project]\nexchange_dir = "../../dual-gpu-exchange"\n' + body, encoding="utf-8")
    assert load_config(config_path).project.exchange_dir == "../../dual-gpu-exchange"   # resolved by app.py against the file
