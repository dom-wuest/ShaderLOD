"""Load persisted surrogate artifacts for replay rendering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import slangpy as spy

from adapter.LUTAttachment import LUTRenderAttachment
from adapter.NeuralAttachment import NeuralAttachment
from lut.buffer import LUTBuffer
from lut.texture import LUTTexture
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
    lut_texture: LUTTexture
    linear: bool
    backend: str = "lut"

    def attach(self, renderer: FragmentRenderer) -> None:
        renderer.attach(LUTRenderAttachment(self.lut_texture, linear=self.linear))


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

    lut = LUTBuffer.load(lut_path)
    lut_texture = LUTTexture(ctx.device, lut)
    return _LUTLoadedSurrogate(lut_texture=lut_texture, linear=linear)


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
