// End-to-end demo of the buffer LUT family.
//
// Use `slangpy.Module.load_from_file` on this shader with the src/lut_buffer/shaders
// directory on the include path, then call any of the functions below from Python.

__exported import ilut;
__exported import buffer_lut;
__exported import fillable_buffer_lut;
import slangpy;

// ─────────────────────────────────────────────────────────────────────────────
// Lookup demos
// ─────────────────────────────────────────────────────────────────────────────

// LUT<float, OUT=3, IN=2>. uv is already in [0,1]^2.
float3 lookup_test<LUT : ILUT<float, 3, 2>>(LUT lut, float2 uv)
{
    let res = lut.lookup({uv.x, uv.y});
    return float3(res[0], res[1], res[2]);
}

// LUT<float, OUT=1, IN=3>. world is in arbitrary space; Mapping<3> handles the transform.
float lookup_w_norm<LUT : ILUT<float, 1, 3>>(LUT lut, Mapping<3> mapping, float3 world)
{
    let coord = mapping.map({world.x, world.y, world.z});
    let res = lut.lookup(coord);
    return res[0];
}

// ─────────────────────────────────────────────────────────────────────────────
// Fill demo
// ─────────────────────────────────────────────────────────────────────────────

// "Interesting" 2D target function used for the fill demo.
float3 target_func_2d(float2 world)
{
    let r2 = world.x * world.x + world.y * world.y;
    return float3(
        sin(3.14159265 * world.x) * 0.5 + 0.5,
        cos(3.14159265 * world.y) * 0.5 + 0.5,
        exp(-r2)
    );
}

// Fill one cell per shader invocation. Dispatch as a 1-D grid over n_cells.
void fill_example(
    FillableBufferLUT<float, 3, 2> lut,
    Mapping<2> mapping,
    uint idx)
{
    let coord = lut.to_coord(idx);             // [0,1]^2 cell-center
    let world = mapping.reverse(coord);        // back to world space
    let v     = target_func_2d({world[0], world[1]});
    lut.fill(idx, {v.x, v.y, v.z});
}

// ─────────────────────────────────────────────────────────────────────────────
// Concrete entry points so slangpy can resolve the generic `lookup_test` /
// `lookup_w_norm` overloads against specific Python-side LUT types.
// ─────────────────────────────────────────────────────────────────────────────

float3 lookup_test_buffer(BufferLUT<float, 3, 2> lut, float2 uv)
{
    return lookup_test(lut, uv);
}

float3 lookup_test_lerp(LerpBufferLUT<float, 3, 2> lut, float2 uv)
{
    return lookup_test(lut, uv);
}

float lookup_w_norm_lerp(LerpBufferLUT<float, 1, 3> lut, Mapping<3> mapping, float3 world)
{
    return lookup_w_norm(lut, mapping, world);
}
