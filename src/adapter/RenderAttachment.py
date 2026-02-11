from slangpy import ShaderCursor


class RenderAttachment:
    """Interface for any attachables to a render pass,
    e.g. buffers, textures, neural networks, etc."""

    def attach(self, cursor: ShaderCursor):
        """Attach this resource to the given shader cursor."""
        raise NotImplementedError("attach() must be implemented by subclasses")
