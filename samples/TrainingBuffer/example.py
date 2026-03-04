from pathlib import Path

import slangpy as spy
import numpy as np
import matplotlib.pyplot as plt

from renderer.Renderer import FragmentRenderer
from renderer.Headless import HeadlessApp
from training_buffer.AtomicTrainingSampleBuffer import (
    AtomicTrainingSampleBuffer,
    AtomicTrainingSampleBufferAttachment,
)

from common.DeviceUtils import create_spy_device


def main():
    """Main entry point for headless example."""
    # Get the sample shader path
    sample_dir = Path(__file__).parent
    shader_path = sample_dir / "example_frag.slang"

    if not shader_path.exists():
        raise FileNotFoundError(f"Shader not found: {shader_path}")

    print(f"Loading shader: {shader_path}")
    print()

    # Create device
    device = create_spy_device(
        include_paths=[sample_dir],
        enable_debug_layers=False,
    )

    # Create renderer
    renderer = FragmentRenderer(
        device=device,
        slang_path=shader_path,
        width=512,
        height=512,
    )

    trainBuf = AtomicTrainingSampleBuffer(
        device,
        dtype=spy.DataType.float32,
        num_elems=128 * 128,
        elem_size=5,
        acceptance_probability=0.1,
    )
    print(f"Created training buffer with capacity for {trainBuf.num_elems} entries.")
    renderer.attach(AtomicTrainingSampleBufferAttachment(trainBuf, "tb"))

    print("Rendering...")
    # Create headless renderer
    headless = HeadlessApp(device, renderer)
    headless.render_and_save()

    count = trainBuf.get_count()
    writes = trainBuf.get_write_count()
    print(f"Number of entries in training buffer: {count}")
    print(f"Number of writes to training buffer: {writes}")
    data = trainBuf.get_data()
    print(f"Shape of training buffer data: {data.shape}, dtype: {data.dtype}")
    print(f"First 5 entries:\n{data[:5]}")

    uv = data[:, :2]
    colors = np.clip(data[:, 2:5], 0, 1)

    plt.scatter(uv[:, 0], uv[:, 1], c=colors, s=1)
    plt.title("UVs colored by sampled color from shader")
    plt.xlabel("U")
    plt.ylabel("V")
    plt.show()

    print()

    module = spy.Module.load_from_file(device, "example_comp.slang")
    draw_to_texture = module["DrawToTexture"]
    get_elem = module["GetElem"]
    get_color = module["GetColor"]

    result_val = get_elem(trainBuf, 1, _result="numpy")
    print(f"First element in training buffer: {result_val}")

    result_val = get_color(trainBuf, 1, _result="numpy")
    print(f"Color from first element in training buffer: {result_val}")

    # Make sure we don't dispatch more threads than we have entries in the buffer
    count = min(count, trainBuf.num_elems)
    tex = device.create_texture(
        width=512,
        height=512,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.unordered_access | spy.TextureUsage.shader_resource,
        label="OutputTexture",
    )

    indices = np.arange(count, dtype=np.uint32)
    draw_to_texture(tex, trainBuf, indices)

    # Convert to bitmap and save
    bitmap = tex.to_bitmap()
    bitmap.vflip()
    bitmap.convert(
        spy.Bitmap.PixelFormat.rgb,
        spy.Bitmap.ComponentType.uint8,
        srgb_gamma=False,
    ).write("output.png")

    print("Saved output to: output.png")


if __name__ == "__main__":
    main()
