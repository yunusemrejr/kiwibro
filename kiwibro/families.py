"""Runtime profiles for model families: what Kiwibro knows about a model that its GGUF does not say.

The direct engine starts every model with the same well-measured defaults (engine.server_args).
Some families run much better with settings of their own: a KV cache type the weights were
trained against, a physical batch size that suits their shape, sampling from the model card,
or a chat-template switch the template needs. A profile holds exactly those, keyed by the
GGUF ``general.architecture``; a family without one runs on the defaults.

Nanbeige4.3-3B (``nanbeige``) is a looped transformer: its 22 layers run twice per token, so
its KV cache is as large as a 44-layer model's (about 180 KB per token at f16, 5.9 GB for a
32K window). Its official Q4_K_M/Q6_K/Q8_0 files were trained with the cache quantized
(QAD + RL-QAT), so the trained cache types cost nothing in quality and cut that cache to a
third. Flash attention must be on for a quantized V cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

# Cache types llama.cpp accepts for -ctk / -ctv.
KV_TYPES = frozenset({"f16", "bf16", "f32", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"})


@dataclass(frozen=True)
class Family:
    """Launch and request settings for one architecture."""

    arch: str
    # Quantization name (upper case, as gguf.FILE_TYPES gives it) -> (K type, V type);
    # "*" is used for any other quantization. Empty: llama.cpp's f16 cache.
    kv_cache: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    flash_attn: str = "auto"  # "on" when a quantized V cache needs it
    ubatch: int | None = None  # physical batch (-ub); None keeps llama.cpp's 512
    # Sampling the model card asks for, applied only where a request names none.
    sampling: Mapping[str, float] = field(default_factory=dict)
    # Chat-template switches sent with every request (a request's own values win).
    template_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def cache_types(self, quantization: str) -> tuple[str, str] | None:
        quant = (quantization or "").upper()
        types = self.kv_cache.get(quant) or self.kv_cache.get("*")
        if not types or not all(t in KV_TYPES for t in types):
            return None
        return types


FAMILIES: dict[str, Family] = {
    "nanbeige": Family(
        arch="nanbeige",
        # The cache types each official file was trained with (model card, 8 Dec 2026).
        kv_cache={"Q4_K_M": ("q5_1", "q5_1"), "Q6_K": ("q8_0", "q5_1"), "Q8_0": ("q8_0", "q8_0"),
                  "*": ("q8_0", "q8_0")},
        flash_attn="on",
        sampling={"top_p": 0.95, "top_k": 20},
        # Earlier turns' reasoning is not replayed in chat (the card's advice for chat and Q&A,
        # and it keeps the prompt prefix stable from turn to turn). Tool calls in the template's
        # JSON form: llama.cpp parses both forms, and Kiwibro's adapter for this model is trained on JSON.
        template_kwargs={"preserve_thinking": False, "tool_call_format": "json"},
    ),
}


def family_of(arch: str | None) -> Family | None:
    return FAMILIES.get(str(arch or "").lower())


def server_flags(family: Family | None, quantization: str, has: Callable[[str], bool]) -> list[str]:
    """llama-server flags a family adds to (or puts in place of) the defaults."""
    if family is None:
        return []
    out: list[str] = []
    types = family.cache_types(quantization)
    needs_fa = types is not None and types[1] not in ("f16", "bf16", "f32")
    if types and has("--cache-type-k") and has("--cache-type-v") and (not needs_fa or has("--flash-attn")):
        out += ["--cache-type-k", types[0], "--cache-type-v", types[1]]
    if family.ubatch and has("--ubatch-size") and has("--batch-size"):
        out += ["--ubatch-size", str(family.ubatch), "--batch-size", str(max(2048, family.ubatch))]
    return out


def flash_attn(family: Family | None) -> str:
    return family.flash_attn if family is not None else "auto"


def request_defaults(family: Family | None, payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` with the family's sampling and template switches filled in where it sets none."""
    if family is None:
        return payload
    out = dict(payload)
    for key, value in family.sampling.items():
        out.setdefault(key, value)
    own = out.get("chat_template_kwargs")
    if family.template_kwargs and (own is None or isinstance(own, Mapping)):
        out["chat_template_kwargs"] = {**family.template_kwargs, **(own or {})}
    return out
