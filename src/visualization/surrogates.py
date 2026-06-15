"""Load persisted surrogate artifacts for replay rendering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import slangpy as spy

from adapter.BufferLUTAttachment import BufferLUTAttachment
from adapter.NeuralAttachment import NeuralAttachment
from lut_buffer import FillableBufferLUT, Mapping
from lut_buffer.buffer_lut import _BufferLUTBase
from renderer.Renderer import FragmentRenderer
from rtxns.NeuralModules import InferenceModule


class LoadedSurrogate(Protocol):
    backend: str

    def attach(self, renderer: FragmentRenderer) -> None: ...


@dataclass(frozen=True)
class SurrogateLoadContext:
    device: spy.Device
    trial_dir: Path


@dataclass
class _MLPLoadedSurrogate:
    inference_module: InferenceModule
    backend: str = "mlp"

    def attach(self, renderer: FragmentRenderer) -> None:
        renderer.attach(NeuralAttachment(self.inference_module, buffer_name="weights"))


@dataclass
class _LUTLoadedSurrogate:
    lut: _BufferLUTBase
    mapping: Mapping
    backend: str = "lut"

    def attach(self, renderer: FragmentRenderer) -> None:
        renderer.attach(BufferLUTAttachment(self.lut, self.mapping))


@dataclass
class _PySRLoadedSurrogate:
    backend: str = "pysr"

    def attach(self, renderer: FragmentRenderer) -> None:
        # The PySR expression is inlined into the per-trial inference shader,
        # so there are no GPU resources to attach.
        return


SurrogateLoader = Callable[[SurrogateLoadContext], LoadedSurrogate]
_SURROGATE_LOADERS: dict[str, SurrogateLoader] = {}


def register_surrogate_loader(backend: str, loader: SurrogateLoader) -> None:
    _SURROGATE_LOADERS[backend.strip().lower()] = loader


def _load_mlp(ctx: SurrogateLoadContext) -> LoadedSurrogate:
    weights_path = ctx.trial_dir / "weights.json"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing MLP weights file: {weights_path}")

    module_dict = json.loads(weights_path.read_text(encoding="utf-8"))
    inference_module = InferenceModule(ctx.device, module_dict)
    return _MLPLoadedSurrogate(inference_module=inference_module)


def _load_lut(ctx: SurrogateLoadContext) -> LoadedSurrogate:
    lut_path = ctx.trial_dir / "lut.npz"
    if not lut_path.is_file():
        raise FileNotFoundError(f"Missing LUT file: {lut_path}")

    hparams_path = ctx.trial_dir / "hparams.json"
    linear = True
    if hparams_path.is_file():
        hparams = json.loads(hparams_path.read_text(encoding="utf-8"))
        linear = str(hparams.get("sampling", "linear")).strip().lower() == "linear"

    fillable, mapping = FillableBufferLUT.load(ctx.device, lut_path)
    if mapping is None:
        raise ValueError(
            f"LUT artifact {lut_path} is missing the persisted Mapping; "
            "regenerate the trial with the buffer-based LUT backend."
        )
    ro_lut = fillable.to_lerp_buffer_lut() if linear else fillable.to_buffer_lut()
    return _LUTLoadedSurrogate(lut=ro_lut, mapping=mapping)


def _load_pysr(ctx: SurrogateLoadContext) -> LoadedSurrogate:
    # No persisted GPU artifact: the expression lives in the inference shader.
    return _PySRLoadedSurrogate()


def load_surrogate(
    backend: str,
    *,
    device: spy.Device,
    trial_dir: Path,
) -> LoadedSurrogate:
    normalized = backend.strip().lower()
    loader = _SURROGATE_LOADERS.get(normalized)
    if loader is None:
        available = ", ".join(sorted(_SURROGATE_LOADERS)) or "<none>"
        raise ValueError(
            f"Unsupported backend '{backend}' for replay rendering. "
            f"Registered loaders: {available}."
        )
    return loader(SurrogateLoadContext(device=device, trial_dir=trial_dir))


register_surrogate_loader("mlp", _load_mlp)
register_surrogate_loader("lut", _load_lut)
register_surrogate_loader("pysr", _load_pysr)
