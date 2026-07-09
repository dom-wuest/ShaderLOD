import sys
from pathlib import Path
import slangpy as spy


def create_spy_device(
    include_paths: list[Path | str] = [],
    enable_debug_layers=False,
    label="",
    enable_compilation_reports=False,
):
    """Create a slangpy device with common settings and auto-detected include paths from imported modules.

    Args:
        include_paths: List of paths to include in compiler search.
        enable_debug_layers: Enable debug layers. Defaults to False.
        label: Device label. Defaults to empty string.
        enable_compilation_reports: Enable compilation reports. Defaults to False.
    """

    spy_dir = Path(spy.__file__).parent / "slang"
    common_shaders_dir = Path(__file__).parent / "shaders"

    auto_include_paths = include_paths + [spy_dir, common_shaders_dir]

    # Auto-detect shader directories from imported modules
    if "rtxns.NeuralModules" in sys.modules:
        from rtxns.NeuralModules import RTXNS_SHADER_DIR

        if RTXNS_SHADER_DIR not in auto_include_paths:
            auto_include_paths.append(RTXNS_SHADER_DIR)

    if "training_buffer.AtomicTrainingSampleBuffer" in sys.modules:
        from training_buffer.AtomicTrainingSampleBuffer import (
            TRAINING_BUFFER_SHADER_PATH,
        )

        if TRAINING_BUFFER_SHADER_PATH not in auto_include_paths:
            auto_include_paths.append(TRAINING_BUFFER_SHADER_PATH)

    # lut_buffer shaders are always discoverable; the module is small and the
    # generated LUT fill/inference shaders need ilut.slang etc. on the path.
    from lut_buffer import SHADER_DIR as LUT_BUFFER_SHADER_DIR

    if LUT_BUFFER_SHADER_DIR not in auto_include_paths:
        auto_include_paths.append(LUT_BUFFER_SHADER_DIR)

    if "training_buffer.TrainingSampleBuffer" in sys.modules:
        from training_buffer.TrainingSampleBuffer import (
            TRAINING_SAMPLE_BUFFER_SHADER_PATH,
        )

        if TRAINING_SAMPLE_BUFFER_SHADER_PATH not in auto_include_paths:
            auto_include_paths.append(TRAINING_SAMPLE_BUFFER_SHADER_PATH)

    device = spy.Device(
        type=spy.DeviceType.vulkan,
        compiler_options=spy.SlangCompilerOptions(
            {
                "include_paths": auto_include_paths,
                "disable_warnings": [
                    "41018",  # Overzealous uninitialized-out-parameter warning
                    "41012",  # Coop vec capability warning
                ],
            }
        ),
        enable_debug_layers=enable_debug_layers,
        label=label,
        enable_compilation_reports=enable_compilation_reports,
    )

    print(f"Selected adapter {device.info.adapter_name} (API: {device.info.api_name})")
    return device
