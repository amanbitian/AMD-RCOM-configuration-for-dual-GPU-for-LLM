"""Choosing a context window before a model loads: the memory estimate, the plan for each GPU, and exact sizes."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

import app
from dual_gpu_setup import load_plan
from dual_gpu_setup.coding_agent import AgentError, _target
from dual_gpu_setup.config import ModelConfig, load_config
from test_model_manager import EXAMPLE, FakeProcess, _manager, _release

GIB = 1024**3
LLAMA = {"general.architecture": "llama", "llama.block_count": 32, "llama.context_length": 131072,
         "llama.embedding_length": 4096, "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8}
HYBRID = {"general.architecture": "qwen35", "qwen35.block_count": 8, "qwen35.context_length": 262144,
          "qwen35.embedding_length": 4096, "qwen35.attention.head_count": 16, "qwen35.attention.head_count_kv": 4,
          "qwen35.attention.key_length": 256, "qwen35.attention.value_length": 256,
          "qwen35.full_attention_interval": 4, "qwen35.ssm.state_size": 128}


# --- how much memory a context takes ------------------------------------------------------------

def test_ordinary_model_caches_every_layer():
    assert load_plan.context_gb(LLAMA, 32768) == pytest.approx(32 * 8 * 128 * 2 * 2 * 32768 / GIB)


def test_hybrid_model_caches_only_its_attention_layers():
    assert load_plan.context_gb(HYBRID, 65536) == pytest.approx(2 * 4 * 256 * 2 * 2 * 65536 / GIB)


def test_hybrid_model_that_does_not_name_its_attention_layers_is_unknown():
    meta = {key: value for key, value in HYBRID.items() if key != "qwen35.full_attention_interval"}
    assert load_plan.context_gb(meta, 65536) is None


def test_zero_heads_mark_layers_without_a_cache():
    meta = {**LLAMA, "llama.block_count": 4, "llama.attention.head_count_kv": [0, 8, 0, 8]}
    assert load_plan.context_gb(meta, 8192) == pytest.approx(2 * 8 * 128 * 2 * 2 * 8192 / GIB)


def test_speculative_and_shared_layers_are_not_counted():
    meta = {**LLAMA, "llama.nextn_predict_layers": 1, "llama.attention.shared_kv_layers": 4}
    assert len(load_plan.layer_windows(meta)) == 28


def test_sliding_window_layers_stop_growing():
    meta = {**{key.replace("llama.", "gemma3."): value for key, value in LLAMA.items()},
            "general.architecture": "gemma3", "gemma3.block_count": 6, "gemma3.attention.sliding_window": 1024}
    small, large = load_plan.context_gb(meta, 32768), load_plan.context_gb(meta, 65536)
    assert large - small == pytest.approx(8 * 128 * 2 * 2 * 32768 / GIB)  # only the one full layer


def test_quantized_cache_is_smaller():
    assert load_plan.context_gb(LLAMA, 32768, "q8_0", "q8_0") < load_plan.context_gb(LLAMA, 32768)


def test_what_does_not_fit_is_reported():
    plan = load_plan.gpu_memory(total=16, other=3, model=10, context=5, working=1)
    assert plan["over_gb"] == 3 and plan["free_gb"] == 0
    plan = load_plan.gpu_memory(total=16, other=3, model=8, context=2, working=1)
    assert plan["over_gb"] == 0 and plan["free_gb"] == 2


@pytest.mark.parametrize("ceiling, expected", [(0, None), (4096, 4096), (70_000, 69_632), (10**9, 131_000)])
def test_largest_size_that_fits(ceiling, expected):
    assert load_plan.largest(lambda tokens: tokens <= ceiling, 131_000) == expected


def test_size_choices_stop_at_the_models_limit():
    assert load_plan.size_choices(40_000, 20_000)[-2:] == [32768, 40_000]
    assert 20_000 in load_plan.size_choices(40_000, 20_000)


# --- the plan for each GPU ----------------------------------------------------------------------

@pytest.fixture
def planner(tmp_path, gguf_writer, monkeypatch):
    def build(meta, size_gb, **policy):
        manager = object.__new__(app.DeploymentManager)
        manager.config = load_config(EXAMPLE)
        for key, value in policy.items():
            setattr(manager.config.policy, key, value)
        manager.lock, manager.handles = threading.RLock(), {}
        manager.sampler = SimpleNamespace(latest=lambda: {"system": {"ram_available_bytes": 30 * GIB}})
        manager.models_by_id = {"m": ModelConfig("m", str(gguf_writer("m.gguf", meta)), size_gb=size_gb)}
        manager._gpu_room = lambda: {"r9700": {"total": 31.7, "other": 0.0}, "9070xt": {"total": 15.8, "other": 3.3}}
        return manager
    return build


def test_plan_covers_both_gpus(planner):
    plan = planner(LLAMA, 5.0).load_plan("m", 32768)
    big, small = plan["targets"]
    assert (big["lane"], small["lane"]) == ("r9700", "9070xt")
    assert big["over_gb"] == small["over_gb"] == 0 and not big["blocked"] and not small["blocked"]
    assert small["largest"] < big["largest"]
    assert plan["ram_free_gb"] == 30


def test_oversized_ordinary_model_is_refused_with_the_amount(planner):
    plan = planner(LLAMA, 5.0).load_plan("m", 131072)  # 16 GB of context
    big, small = plan["targets"]
    assert not big["blocked"] and big["over_gb"] == 0
    assert small["blocked"] and small["over_gb"] == pytest.approx(5 + 16 + 0.7 - 12.5, abs=.05)


def test_oversized_hybrid_model_loads_and_spills(planner):
    """The load checks do not know a hybrid model's context cost, so it goes ahead: the plan has to say where to."""
    target = planner(HYBRID, 10.0).load_plan("m", 262144)["targets"][1]
    assert target["blocked"] is None and target["over_gb"] > 0
    assert target["largest"] and target["largest"] < 262144


def test_split_model_divides_between_the_gpus(planner):
    plan = planner(LLAMA, 12.0).load_plan("m", 32768, multi=True, tensor_split="3,1")
    big, small = plan["targets"]
    assert big["model_gb"] == pytest.approx(9, abs=.1) and small["model_gb"] == pytest.approx(3, abs=.1)
    assert big["largest"] == small["largest"]


def test_automatic_size_for_the_coding_agent(planner):
    plan = planner(LLAMA, 2.0, coding_context=65536).load_plan("m", 0, "9070xt", coding=True)
    assert plan["context_window"] == 65536


def test_unknown_model_is_an_error(planner):
    with pytest.raises(app.AppError):
        planner(LLAMA, 2.0).load_plan("other", 4096)


# --- moving what does not fit to system RAM -----------------------------------------------------

MOE = {**LLAMA, "llama.expert_count": 64}


def _spec(manager, context=8192, **raw):
    return manager._validate_profile("single_gpu", {"mode": "single_gpu", "model": {
        "model": "m", "lane": "9070xt", "context_window": context, **raw}})[0]


def test_a_model_too_big_for_the_gpu_is_refused_unless_ram_was_asked_for(planner):
    manager = planner(MOE, 20.0)
    with pytest.raises(app.AppError, match="Choose another GPU"):
        _spec(manager)
    assert manager.check_fit("m", "9070xt", 8192)["fits"] is False  # other programs are told the same as before
    spec = _spec(manager, ram_offload=True)
    flag, count = spec["model"].extra_args
    assert flag == "--n-cpu-moe" and 1 < int(count) <= 32
    # the rest, with its context and headroom, fits what other programs leave free (15.8 - 3.3)
    assert manager._vram_need_gb(spec)["9070xt"] <= 12.5
    assert 8 < spec["model"].offload_gb < 12


def test_a_model_without_experts_keeps_whole_layers_in_ram(planner):
    spec = _spec(planner(LLAMA, 14.0), ram_offload=True)
    assert spec["model"].extra_args == [] and 0 < spec["model"].gpu_layers < 32


def test_a_model_that_fits_is_left_alone(planner):
    spec = _spec(planner(MOE, 5.0), ram_offload=True)
    assert spec["model"].extra_args == [] and spec["model"].offload_gb == 0


def test_a_model_placed_by_hand_is_left_alone(planner):
    manager = planner(MOE, 20.0)
    manager.models_by_id["m"].extra_args = ["--n-cpu-moe", "2"]
    with pytest.raises(app.AppError):
        _spec(manager, ram_offload=True)


def test_it_is_refused_when_system_ram_is_short(planner):
    manager = planner(MOE, 20.0)
    manager.sampler = SimpleNamespace(latest=lambda: {"system": {"ram_available_bytes": 6 * GIB}})
    with pytest.raises(app.AppError, match="system RAM"):
        _spec(manager, ram_offload=True)


def test_the_model_being_replaced_gives_back_its_ram(planner):
    manager = planner(MOE, 20.0)
    sample = {"system": {"ram_available_bytes": 6 * GIB}, "servers": [{"lane_keys": ["r9700"], "rss_bytes": 10 * GIB}]}
    manager.sampler = SimpleNamespace(latest=lambda: sample)
    with pytest.raises(app.AppError, match="system RAM"):
        _spec(manager, ram_offload=True)  # held for the other GPU
    sample["servers"][0]["lane_keys"] = ["9070xt"]
    assert _spec(manager, ram_offload=True)["model"].offload_gb > 8


def test_the_plan_says_how_much_goes_to_ram(planner):
    small = planner(MOE, 20.0).load_plan("m", 8192, offload=True)["targets"][1]
    assert small["blocked"] is None and small["over_gb"] == 0 and small["offload_gb"] > 8
    assert small["largest"] is None  # no size fits on the GPU alone
    step = next(s for s in small["steps"] if s["tokens"] == 8192)
    assert step["offload_gb"] == small["offload_gb"] and not step["blocked"]
    refused = planner(MOE, 20.0).load_plan("m", 8192)["targets"][1]
    assert refused["blocked"] and refused["offload_gb"] == 0


def test_a_restart_remembers_that_a_model_was_offloaded(planner):
    manager = planner(MOE, 20.0)
    spec = _spec(manager, ram_offload=True)
    manager.handles = {"9070xt": app.ServerHandle("9070xt", spec["model"], spec["lanes"], FakeProcess())}
    manager.active_profile = None
    manager._refresh_profile_locked({"9070xt": "m"})
    assert manager.active_profile["models"][0]["ram_offload"] is True


# --- a size the person chose --------------------------------------------------------------------

@pytest.fixture
def exact(tmp_path):
    manager = _manager(tmp_path, {("a", "r9700"), ("a", "9070xt")})
    validate = manager._validate_profile
    manager._validate_profile = lambda mode, profile: [
        {**validate(mode, profile)[0], "context": profile["model"].get("context_window", 16384)}]

    def make_process(spec, _run_dir):
        process = FakeProcess(spec["context"])
        manager.processes.append(process)
        return process

    manager._make_process = make_process
    manager._trained_context = lambda _source: 262144
    return manager


def test_chosen_size_reloads_the_model_on_the_same_gpu(exact):
    _release(exact.ensure_model("a", "r9700")[1])
    target, handle = exact.ensure_model("a", context=65536, exact=True)
    assert target == "r9700" and handle.process.ctx_size == 65536
    assert exact.processes[0].stopped and len(exact.handles) == 1


def test_chosen_size_already_loaded_is_reused(exact):
    _release(exact.ensure_model("a", context=65536, exact=True)[1])
    _release(exact.ensure_model("a", context=65536, exact=True)[1])
    assert len(exact.processes) == 1


def test_automatic_size_leaves_a_loaded_model_alone(exact):
    _release(exact.ensure_model("a", context=65536, exact=True)[1])
    _target_lane, handle = exact.ensure_model("a", context=32768)
    assert handle.process.ctx_size == 65536


def test_chosen_size_never_stops_a_busy_model(exact):
    exact.ensure_model("a", "r9700")  # still claimed
    with pytest.raises(app.AppError):
        exact.ensure_model("a", context=65536, exact=True)
    assert not exact.processes[0].stopped


def test_chosen_size_is_capped_at_the_models_limit(exact):
    _target_lane, handle = exact.ensure_model("a", context=1_000_000, exact=True)
    assert handle.process.ctx_size == 262144


@pytest.mark.parametrize("value", ["64k", 12, -1, 2.5, True])
def test_coding_session_rejects_a_bad_size(value):
    with pytest.raises(AgentError):
        _target({"model": "m", "context_window": value})


def test_coding_session_size_defaults_to_automatic():
    assert _target({"model": "m"})["context_window"] == 0
    assert _target({"model": "m", "context_window": 65536})["context_window"] == 65536
