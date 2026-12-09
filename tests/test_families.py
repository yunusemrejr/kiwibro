"""Runtime profiles per model family (kiwibro/families.py) and how the engine applies them."""

from __future__ import annotations

from typing import Any

from kiwibro import families
from kiwibro.engine import LocalModel, Runtime, adapt_payload, server_args

RUNTIME = Runtime(path="/opt/llama/llama-server", version="b12443", kind="vulkan", source="own")


def nanbeige(quant: str = "Q4_K_M", **changes: Any) -> LocalModel:
    values: dict[str, Any] = {
        "id": "nanbeige/nanbeige4.3-3b", "path": f"/models/Nanbeige/Nanbeige4.3-3B-{quant}.gguf",
        "size_bytes": 1, "publisher": "Nanbeige", "repo": "Nanbeige4.3-3B-GGUF", "arch": "nanbeige",
        "quantization": quant,
    }
    values.update(changes)
    return LocalModel(**values)


def build(model: LocalModel, flags: frozenset[str] = frozenset()) -> list[str]:
    return server_args(RUNTIME, flags, model, port=8123, api_key="k", context_length=32768, parallel=1,
                       threads=6, cache_ram_mb=None)


def after(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_nanbeige_runs_with_the_cache_types_each_file_was_trained_with():
    for quant, (k, v) in {"Q4_K_M": ("q5_1", "q5_1"), "Q6_K": ("q8_0", "q5_1"), "Q8_0": ("q8_0", "q8_0"),
                          "IQ4_XS": ("q8_0", "q8_0")}.items():
        args = build(nanbeige(quant))
        assert (after(args, "--cache-type-k"), after(args, "--cache-type-v")) == (k, v), quant
        # A quantized V cache needs flash attention.
        assert after(args, "--flash-attn") == "on"


def test_quantized_cache_is_left_out_when_the_runtime_lacks_flash_attention_or_the_flags():
    known = frozenset({"--cache-type-k", "--cache-type-v", "--jinja", "--ctx-size"})
    args = build(nanbeige(), known)
    assert "--cache-type-k" not in args and "--flash-attn" not in args

    args = build(nanbeige(), frozenset({"--flash-attn", "--jinja"}))
    assert "--cache-type-k" not in args and after(args, "--flash-attn") == "on"


def test_other_families_keep_the_defaults():
    model = nanbeige(arch="qwen3", id="qwen/qwen3-4b", path="/models/qwen3-4b-Q4_K_M.gguf")
    args = build(model)
    assert "--cache-type-k" not in args and "--cache-type-v" not in args
    assert after(args, "--flash-attn") == "auto"
    assert families.family_of("qwen3") is None and families.family_of(None) is None


def test_requests_get_the_card_sampling_only_where_they_set_none():
    family = families.family_of("nanbeige")
    out = adapt_payload({"model": "m", "messages": [], "temperature": 0.3, "top_p": 0.8}, family)
    assert out["top_p"] == 0.8 and out["top_k"] == 20 and out["temperature"] == 0.3
    assert out["chat_template_kwargs"] == {"preserve_thinking": False, "tool_call_format": "json"}


def test_a_requests_own_template_switches_win_and_thinking_off_still_applies():
    family = families.family_of("nanbeige")
    out = adapt_payload({"model": "m", "reasoning_effort": "none",
                         "chat_template_kwargs": {"preserve_thinking": True}}, family)
    assert out["chat_template_kwargs"] == {"preserve_thinking": True, "tool_call_format": "json",
                                         "enable_thinking": False}


def test_without_a_family_the_payload_is_unchanged_by_profiles():
    assert adapt_payload({"model": "m"}) == {"model": "m", "cache_prompt": True}


def test_unknown_cache_types_are_never_passed_to_the_server():
    bad = families.Family(arch="x", kv_cache={"*": ("q3_weird", "f16")})
    assert bad.cache_types("Q4_K_M") is None
    assert families.server_flags(bad, "Q4_K_M", lambda flag: True) == []


def test_a_caller_value_that_is_not_a_mapping_is_left_for_the_server_to_refuse():
    fam = families.family_of("nanbeige")
    out = families.request_defaults(fam, {"chat_template_kwargs": "on"})
    assert out["chat_template_kwargs"] == "on"
    assert out["top_k"] == 20
