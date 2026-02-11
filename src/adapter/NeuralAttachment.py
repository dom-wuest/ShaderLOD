from .RenderAttachment import RenderAttachment
from rtxns.NeuralModules import InferenceModule

import slangpy as spy


class NeuralAttachment(RenderAttachment):
    def __init__(self, inference_module: InferenceModule, buffer_name: str = "weights"):
        self.inference_module = inference_module
        self.buffer_name = buffer_name

    def attach(self, cursor: spy.ShaderCursor):
        """Attach the neural module parameters to the shader cursor."""
        assert len(self.inference_module.parameters()) == 1, (
            "Only one parameter buffer supported in this example"
        )
        weights_storage = self.inference_module.parameters()[0].storage
        if not cursor.has_field(self.buffer_name):
            raise ValueError(
                f"Shader cursor does not have '{self.buffer_name}' field for neural attachment"
            )
        cursor[self.buffer_name] = weights_storage
