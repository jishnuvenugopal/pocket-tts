import logging
from dataclasses import dataclass

import torch
from torch import nn

logger = logging.getLogger(__name__)

_SUPPORTED_QUANTIZATION_MODES = {"int8"}
_PREFERRED_ENGINES = ("qnnpack", "x86", "fbgemm", "onednn")


@dataclass(frozen=True)
class QuantizationReport:
    mode: str
    engine: str | None
    target_linear_count: int
    quantized_linear_count: int
    remaining_float_linear_count: int


def normalize_quantization_mode(quantization: str | None) -> str | None:
    if quantization is None:
        return None

    normalized = quantization.strip().lower()
    if normalized in {"", "none"}:
        return None

    if normalized not in _SUPPORTED_QUANTIZATION_MODES:
        supported = ", ".join(["none", *sorted(_SUPPORTED_QUANTIZATION_MODES)])
        raise ValueError(
            f"Unsupported quantization mode {quantization!r}. Supported values: {supported}."
        )

    return normalized


def _is_dynamic_quantized_linear(module: nn.Module) -> bool:
    cls = module.__class__
    return cls.__name__ == "Linear" and "quantized.dynamic" in cls.__module__


def _count_dynamic_quantized_linears(module: nn.Module) -> int:
    return sum(1 for submodule in module.modules() if _is_dynamic_quantized_linear(submodule))


def _pick_quantized_engine() -> str:
    supported = [
        engine for engine in torch.backends.quantized.supported_engines if engine != "none"
    ]
    current = torch.backends.quantized.engine

    if current in supported:
        return current

    for preferred in _PREFERRED_ENGINES:
        if preferred in supported:
            torch.backends.quantized.engine = preferred
            return preferred

    if supported:
        torch.backends.quantized.engine = supported[0]
        return supported[0]

    raise RuntimeError(
        "No quantized engine available for int8 dynamic quantization. "
        f"supported_engines={torch.backends.quantized.supported_engines}, "
        f"current_engine={torch.backends.quantized.engine!r}"
    )


def apply_quantization(model: nn.Module, quantization: str | None) -> QuantizationReport:
    mode = normalize_quantization_mode(quantization)
    if mode is None:
        return QuantizationReport(
            mode="none",
            engine=None,
            target_linear_count=0,
            quantized_linear_count=0,
            remaining_float_linear_count=0,
        )

    if not hasattr(model, "flow_lm"):
        raise ValueError("Quantization expects a model with a `flow_lm` attribute.")

    target_linear_count = sum(
        1 for module in model.flow_lm.modules() if isinstance(module, nn.Linear)
    )
    engine = _pick_quantized_engine()

    logger.info(
        "Applying quantization mode '%s' to FlowLM (target nn.Linear modules: %s, engine: %s)",
        mode,
        target_linear_count,
        engine,
    )

    try:
        model.flow_lm = torch.quantization.quantize_dynamic(
            model.flow_lm,
            {nn.Linear},
            dtype=torch.qint8,
        )
    except Exception as exc:  # pragma: no cover - error path depends on local backend/runtime
        raise RuntimeError(
            f"Failed to apply quantization mode '{mode}' with engine '{engine}': {exc}"
        ) from exc

    quantized_linear_count = _count_dynamic_quantized_linears(model.flow_lm)
    remaining_float_linear_count = sum(
        1 for module in model.flow_lm.modules() if isinstance(module, nn.Linear)
    )

    logger.info(
        (
            "Quantization applied (mode=%s, engine=%s, quantized_linears=%s, "
            "remaining_float_linears=%s)"
        ),
        mode,
        engine,
        quantized_linear_count,
        remaining_float_linear_count,
    )

    return QuantizationReport(
        mode=mode,
        engine=engine,
        target_linear_count=target_linear_count,
        quantized_linear_count=quantized_linear_count,
        remaining_float_linear_count=remaining_float_linear_count,
    )
