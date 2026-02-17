import sys
from pathlib import Path
import slangpy as spy


def create_spy_device(caller_file, **kwargs):
    """Create a slangpy device with automatically detected include paths."""
    include_paths = [Path(caller_file).parent]

    # Auto-detect shader directories from imported modules
    if "rtxns.NeuralModules" in sys.modules:
        from rtxns.NeuralModules import RTXNS_SHADER_DIR

        include_paths.append(RTXNS_SHADER_DIR)

    if "training_buffer.TrainingBuffer" in sys.modules:
        from training_buffer.TrainingBuffer import TRAINING_BUFFER_SHADER_PATH

        include_paths.append(TRAINING_BUFFER_SHADER_PATH)

    # Merge with any user-provided include paths
    if "include_paths" in kwargs:
        include_paths.extend(kwargs["include_paths"])

    kwargs["include_paths"] = include_paths
    return spy.create_device(**kwargs)
