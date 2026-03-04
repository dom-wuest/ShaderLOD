"""
Core fragment shader renderer for SlangPy.
Handles device initialization, pipeline creation, and rendering logic.
Independent of shader configuration - works with any slang file.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import slangpy as spy

from adapter.RenderAttachment import RenderAttachment


class FragmentRenderer:
    """
    Core renderer that manages the graphics pipeline for fragment shaders.
    Can be used with both windowed and headless rendering.
    """

    def __init__(
        self,
        device: spy.Device,
        slang_path: Union[str, Path],
        width: int = 800,
        height: int = 600,
        vertex_entry_point: str = "vertex_main",
        fragment_entry_point: str = "fragment_main",
    ):
        """
        Initialize the fragment shader renderer.

        Args:
            device: slangpy Device instance
            slang_path: Path to the slang shader file
            width: Render target width
            height: Render target height
            vertex_entry_point: Name of the vertex shader entry point
            fragment_entry_point: Name of the fragment shader entry point
        """
        self.device = device
        self.slang_path = Path(slang_path)
        self.width = width
        self.height = height
        self.vertex_entry_point = vertex_entry_point
        self.fragment_entry_point = fragment_entry_point

        if not self.slang_path.exists():
            raise FileNotFoundError(f"Shader file not found: {self.slang_path}")

        self.attachments: list[RenderAttachment] = []

        # GPU timing support
        self._setup_timing_queries()

        # Create fullscreen quad vertices (two triangles covering NDC space)
        self.vertices = np.array(
            [
                -1.0,
                -1.0,  # Bottom-left
                1.0,
                -1.0,  # Bottom-right
                -1.0,
                1.0,  # Top-left
                1.0,
                1.0,  # Top-right
            ],
            dtype=np.float32,
        )

        self.indices = np.array([0, 1, 2, 1, 3, 2], dtype=np.uint32)

        # Initialize rendering resources
        self._setup_buffers()
        self._setup_render_texture()
        self._setup_pipeline()

    def _setup_buffers(self) -> None:
        """Create vertex and index buffers for the fullscreen quad."""
        self.vertex_buffer = self.device.create_buffer(
            usage=spy.BufferUsage.vertex_buffer | spy.BufferUsage.shader_resource,
            label="fullscreen_quad_vertices",
            data=self.vertices,
        )

        self.index_buffer = self.device.create_buffer(
            usage=spy.BufferUsage.index_buffer | spy.BufferUsage.shader_resource,
            label="fullscreen_quad_indices",
            data=self.indices,
        )

    def _setup_timing_queries(self) -> None:
        """Create query pool and readback buffer for GPU timestamps."""
        # Create query pool for timestamp queries (2 queries: start and end)
        self.query_pool = self.device.create_query_pool(
            type=spy.QueryType.timestamp,
            count=2,
        )

        # Create buffer to read back query results
        # Each timestamp is 8 bytes (uint64)
        self.timestamp_buffer = self.device.create_buffer(
            usage=spy.BufferUsage.none,  # Readback buffer
            label="timestamp_readback",
            size=16,  # 2 timestamps * 8 bytes
        )

        # Store last render duration in nanoseconds
        self.last_render_duration_ns: Optional[int] = None
        self.last_render_duration_float: Optional[float] = None

    def attach(self, attachment: RenderAttachment) -> None:
        """Attach a render resource (e.g., texture) to the renderer."""
        self.attachments.append(attachment)

    def detach(self, attachment: RenderAttachment) -> None:
        """Detach a previously attached render resource."""
        if attachment in self.attachments:
            self.attachments.remove(attachment)

    def _setup_render_texture(self) -> None:
        """Create the render target texture."""
        self.render_texture = self.device.create_texture(
            format=spy.Format.rgba32_float,
            width=self.width,
            height=self.height,
            usage=spy.TextureUsage.render_target | spy.TextureUsage.shader_resource,
            label="fragment_render_target",
        )

    def _setup_pipeline(self) -> None:
        """Load shader program and create the render pipeline."""
        # Define input layout for position data
        self.input_layout = self.device.create_input_layout(
            input_elements=[
                {
                    "semantic_name": "POSITION",
                    "semantic_index": 0,
                    "format": spy.Format.rg32_float,
                }
            ],
            vertex_streams=[{"stride": 8}],  # 2 floats * 4 bytes = 8 bytes
        )

        # Load the shader program with vertex and fragment entry points
        self.program = self.device.load_program(
            str(self.slang_path), [self.vertex_entry_point, self.fragment_entry_point]
        )

        # Create the render pipeline
        self.pipeline = self.device.create_render_pipeline(
            program=self.program,
            input_layout=self.input_layout,
            targets=[{"format": spy.Format.rgba32_float}],
        )

    def render(self, uniforms: Optional[Dict[str, Any]] = None) -> spy.Texture:
        """
        Render the fragment shader to the render texture.

        Args:
            uniforms: Optional dictionary of uniform values to pass to the shader

        Returns:
            The rendered texture
        """
        command_encoder = self.device.create_command_encoder()

        # Write start timestamp
        command_encoder.write_timestamp(self.query_pool, 0)

        with command_encoder.begin_render_pass(
            {"color_attachments": [{"view": self.render_texture.create_view({})}]}
        ) as pass_encoder:
            shader_object = pass_encoder.bind_pipeline(self.pipeline)
            pass_encoder.set_render_state(
                {
                    "viewports": [
                        spy.Viewport.from_size(
                            self.render_texture.width, self.render_texture.height
                        )
                    ],
                    "scissor_rects": [
                        spy.ScissorRect.from_size(
                            self.render_texture.width, self.render_texture.height
                        )
                    ],
                    "vertex_buffers": [self.vertex_buffer],
                    "index_buffer": self.index_buffer,
                    "index_format": spy.IndexFormat.uint32,
                }
            )

            cursor = spy.ShaderCursor(shader_object)
            if not cursor.has_field("pc"):
                raise ValueError(
                    "Shader does not have expected 'pc' field for shader constants"
                )

            pc_struct = cursor["pc"]

            def _assign_vector_uniform(name: str, values: tuple[float, ...]) -> None:
                # Try exact size first, then gracefully downcast (e.g. float4 -> float2 shaders).
                constructors = {2: spy.float2, 3: spy.float3, 4: spy.float4}
                attempted: set[int] = set()
                for size in (len(values), 4, 3, 2):
                    if (
                        size not in constructors
                        or size in attempted
                        or len(values) < size
                    ):
                        continue
                    attempted.add(size)
                    try:
                        pc_struct[name] = constructors[size](*values[:size])
                        return
                    except Exception:
                        continue
                raise ValueError(
                    f"Could not bind vector uniform '{name}' with {len(values)} value(s)"
                )

            # If uniforms are provided, bind them to matching fields in pc.
            if uniforms:
                for name, value in uniforms.items():
                    if not pc_struct.has_field(name):
                        raise ValueError(f"Unknown uniform: {name}")

                    if isinstance(value, (tuple, list)):
                        if len(value) == 2:
                            _assign_vector_uniform(
                                name, (float(value[0]), float(value[1]))
                            )
                        elif len(value) == 3:
                            _assign_vector_uniform(
                                name,
                                (float(value[0]), float(value[1]), float(value[2])),
                            )
                        elif len(value) == 4:
                            _assign_vector_uniform(
                                name,
                                (
                                    float(value[0]),
                                    float(value[1]),
                                    float(value[2]),
                                    float(value[3]),
                                ),
                            )
                        else:
                            raise ValueError(
                                f"Unsupported uniform vector length for '{name}': {len(value)}"
                            )
                    elif hasattr(value, "x") and hasattr(value, "y"):
                        # Support slangpy-like vector types used by apps and shadertoy uniforms.
                        if hasattr(value, "z") and hasattr(value, "w"):
                            _assign_vector_uniform(
                                name,
                                (
                                    float(value.x),
                                    float(value.y),
                                    float(value.z),
                                    float(value.w),
                                ),
                            )
                        elif hasattr(value, "z"):
                            _assign_vector_uniform(
                                name,
                                (
                                    float(value.x),
                                    float(value.y),
                                    float(value.z),
                                ),
                            )
                        else:
                            _assign_vector_uniform(
                                name, (float(value.x), float(value.y))
                            )
                    elif isinstance(value, bool):
                        pc_struct[name] = int(value)
                    elif isinstance(value, int):
                        pc_struct[name] = int(value)
                    elif isinstance(value, float):
                        pc_struct[name] = float(value)
                    elif isinstance(value, np.generic):
                        pc_struct[name] = float(value.item())
                    else:
                        raise ValueError(
                            f"Unsupported uniform type for '{name}': {type(value).__name__}"
                        )

            # Bind all configured attachments (e.g., textures, buffers, ...)
            for attachment in self.attachments:
                attachment.attach(cursor)

            pass_encoder.draw_indexed({"vertex_count": 6})  # 6 vertices for 2 triangles

        # Write end timestamp after render pass
        command_encoder.write_timestamp(self.query_pool, 1)

        # Resolve query results to buffer
        command_encoder.resolve_query(
            query_pool=self.query_pool,
            index=0,
            count=2,
            buffer=self.timestamp_buffer,
            offset=0,
        )
        self.device.submit_command_buffer(command_encoder.finish())

        return self.render_texture

    def get_last_render_duration_ms(self) -> Optional[float]:
        """Get the duration of the last render in milliseconds.

        Returns:
            Render duration in milliseconds, or None if not available
        """
        # TODO: This takes quite a while, optimize if possible
        # Only wait and read back if actually needed, otherwise ignore to save time
        # Wait for GPU to finish
        self.device.wait_for_idle()

        # Read timestamp data (2 x uint64)
        timestamp_data = self.timestamp_buffer.to_numpy()
        timestamps = timestamp_data.view(np.uint64)

        if len(timestamps) >= 2:
            start_ns = timestamps[0]
            end_ns = timestamps[1]
            last_render_duration_ns = int(end_ns - start_ns)
            assert last_render_duration_ns >= 0, "Negative GPU timestamp duration"
            return last_render_duration_ns / 1_000_000.0

    def resize(self, width: int, height: int) -> None:
        """
        Resize the render target.

        Args:
            width: New width
            height: New height
        """
        if width == self.width and height == self.height:
            return

        self.width = width
        self.height = height
        self._setup_render_texture()

    def cleanup(self) -> None:
        """Clean up resources."""
        # Resources are automatically managed by slangpy
        pass
