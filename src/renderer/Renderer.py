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
from common.GpuProfiler import COLOR_RENDER, GpuProfiler


class FragmentRenderer:
    """
    Core renderer that manages the graphics pipeline for fragment shaders.
    Can be used with both windowed and headless rendering.

    Timing is not baked into the renderer. Attach a :class:`GpuProfiler` via
    :meth:`set_profiler` (or pass ``profiler=...`` at construction) to have
    every ``render()`` call wrapped in a named region. The caller drives the
    measurement window by deciding when to call ``profiler.collect()``.
    """

    def __init__(
        self,
        device: spy.Device,
        slang_path: Union[str, Path],
        width: int = 800,
        height: int = 600,
        vertex_entry_point: str = "vertex_main",
        fragment_entry_point: str = "fragment_main",
        profiler: Optional[GpuProfiler] = None,
        profiler_region_name: str = "render",
        link_options: Optional[Dict[str, Any]] = None,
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
            profiler: Optional GpuProfiler — when supplied, every render is
                wrapped in a named region.
            profiler_region_name: Region name to use when ``profiler`` is set.
            link_options: Optional Slang link options for ``load_program``, e.g.
                the ``dump_intermediates`` pair from
                :class:`common.SpirvCapture.SpirvCapture` that archives the
                SPIR-V this pipeline is built from.
        """
        self.device = device
        self.slang_path = Path(slang_path)
        self.width = width
        self.height = height
        self.vertex_entry_point = vertex_entry_point
        self.fragment_entry_point = fragment_entry_point
        # Always-on profiler: when the caller doesn't provide one, create a
        # markers-only instance so render() never needs to branch.
        self.profiler = (
            profiler
            if profiler is not None
            else GpuProfiler(device, timestamps_enabled=False)
        )
        self.profiler_region_name = profiler_region_name
        self.link_options = link_options

        if not self.slang_path.exists():
            raise FileNotFoundError(f"Shader file not found: {self.slang_path}")

        self.attachments: list[RenderAttachment] = []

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

    def set_profiler(
        self,
        profiler: GpuProfiler,
        *,
        region_name: Optional[str] = None,
    ) -> None:
        """Swap the attached profiler.

        ``region_name`` overrides the region label; otherwise the existing
        ``profiler_region_name`` is preserved. Pass a markers-only
        ``GpuProfiler(device, timestamps_enabled=False)`` to "detach"
        timing without losing debug-group labels.
        """
        self.profiler = profiler
        if region_name is not None:
            self.profiler_region_name = region_name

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
            str(self.slang_path),
            [self.vertex_entry_point, self.fragment_entry_point],
            None,
            self.link_options,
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

        with self.profiler.region(
            command_encoder,
            self.profiler_region_name,
            color=COLOR_RENDER,
        ):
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

                def _assign_vector_uniform(
                    name: str, values: tuple[float, ...]
                ) -> None:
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

                pass_encoder.draw_indexed(
                    {"vertex_count": 6}
                )  # 6 vertices for 2 triangles

        self.device.submit_command_buffer(command_encoder.finish())

        return self.render_texture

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
