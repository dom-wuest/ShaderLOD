# Samples

This directory contains example applications demonstrating various features of the shader function LOD framework.

## RenderApps

### headless_example.py
Demonstrates headless rendering using Slangpy shaders. Renders a simple gradient shader to disk as images and video without requiring a window.

### windowed_example.py
Interactive windowed rendering example showing how to display shader output in real-time using the windowed renderer.

### shadertoy_windowed_config.py
Interactive windowed sample that loads a converted Shadertoy directly from `slangtoys/<id>/shader.json`, auto-selects the `image` pass (`renderpass_<idx>.slang`), and attaches supported inputs (textures/cubemaps/volumes) from `media/`.

Run:
```bash
uv run samples/RenderApps/shadertoy_windowed_config.py --config slangtoys/4slGD4/shader.json
```

## SlangpyTraining

### SlangpyTraining.py
Training example for neural modules using cooperative vector operations. Demonstrates training different MLP architectures using slangpy compute shaders. Exports trained model weights to JSON.

## SlangpyInference

### SlangpyInference.py
Inference example that loads pre-trained neural network weights and runs inference in a graphics pipeline. Renders the neural network output interactively in a window.

## Textures

### example.py
Demonstrates texture sampling and attachment to renderers. Shows how to load images as textures and sample them in fragment shaders with configurable filtering and wrapping modes.

## TrainBuffer

### example.py
Shows usage of training buffers for collecting data from graphics pipelines. Demonstrates writing shader outputs to structured buffers and reading back data for analysis or training.
