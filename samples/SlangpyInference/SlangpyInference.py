# This software contains source code provided by NVIDIA Corporation.
# Adapted from the NVIDIA RTX Neural Shading (RTXNS) SDK samples, see
# ATTRIBUTION.md and LICENSES/NVIDIA_RTX_SDK_LICENSE.txt.
"""
Windowed rendering example.
Demonstrates loading a simple shader and rendering it in a window.
"""

import json
from pathlib import Path

import slangpy as spy

from renderer.Renderer import FragmentRenderer
from renderer.Windowed import WindowedApp
from rtxns.NeuralModules import InferenceModule
from adapter.NeuralAttachment import NeuralAttachment

from common.DeviceUtils import create_spy_device


def main():
    """Main entry point for windowed example."""
    # Get the sample shader path
    sample_dir = Path(__file__).parent
    shader_path = sample_dir / "SlangpyInference.slang"

    output_dir = sample_dir.parent.parent / "output"

    # Create device
    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
    )

    if not shader_path.exists():
        raise FileNotFoundError(f"Shader not found: {shader_path}")

    models = ["BasicMLP", "FrequencyEncoding", "MoreWeights"]

    model_name = models[2]  # Change index to select different model

    model_file = output_dir / f"SlangpyTraining-{model_name}-weights.json"
    if not model_file.exists():
        raise FileNotFoundError(
            f"No model weights found: {model_file}. Please run SlangpyTraining.py first to generate the model weights."
        )

    with open(model_file, "r") as f:
        model_dict = json.load(f)

    model = InferenceModule(device, model_dict)

    # create an inference initializer file for later use
    defines = [
        ("MODEL_TYPE", f"{model.inference_type_name}"),
        ("MODEL_INITIALIZER", f"{model.get_initializer()}"),
        ("VECTOR_FORMAT", model.elem_name),
    ]
    with open(sample_dir / "model_initializer_autogen.h", "w") as f:
        for d in defines:
            f.write(f"#define {d[0]} {d[1]}\n")

    # Create window
    window = spy.Window(width=1280, height=720, resizable=False)

    # Create renderer
    renderer = FragmentRenderer(
        device=device,
        slang_path=shader_path,
        width=window.width,
        height=window.height,
    )

    renderer.attach(NeuralAttachment(model, buffer_name="weights"))

    # Create windowed app and run
    app = WindowedApp(
        device,
        window,
        renderer,
        title_pattern=f"Slangpy Inference - {model_name} - {{}} FPS",
    )
    app.run()


if __name__ == "__main__":
    main()
