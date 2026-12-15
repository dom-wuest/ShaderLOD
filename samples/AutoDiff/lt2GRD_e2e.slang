// The section between "SHADERTOY BEGIN" and "SHADERTOY END" is based on "Spherical Harmonics lighting" by jimmikaelkael (2015)
// https://www.shadertoy.com/view/lt2GRD
// Original license: CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
// Changes: converted from GLSL to Slang and modified for this project.
// As an adaptation, this file is licensed under CC BY-NC-SA 4.0 as well,
// NOT under the MIT license of the rest of this repository.
//
// Notes from the original author: the lighting uses the 9-coefficient
// spherical harmonics irradiance approximation by Ravi Ramamoorthi and
// Pat Hanrahan (2001), http://graphics.stanford.edu/papers/envmap/ .
// The coefficients were computed from the Grace Cathedral light probe by
// Paul Debevec, http://www.pauldebevec.com/Probes/ .

// End-to-end MLP training for a shadertoy shader via Slang backward-mode autodiff.
//
// Architecture:
//   • renderImage        – reference render with true analytic params (forward only)
//   • renderImageMLP     – forward render with MLP replacing the target function (differentiable)
//   • perPixelLossMLP    – per-pixel MSE between MLP render and reference (differentiable)
//   • E2ETrainStep       – one dispatch per pixel; accumulates weight gradients via bwd_diff
//   • OptimizerStep      – per-weight Adam update; call once per element after a full frame
//
// To adapt to a different shadertoy:
//   1. Replace the block between "SHADERTOY BEGIN" and "SHADERTOY END".
//   2. Update MLP_FAN_IN / MLP_FAN_OUT to match the target function's float count.
//   3. Adjust the MLP input/output conversion inside mainImageMLP accordingly.

import slangpy;
__exported import NeuralModules;   // resolved via RTXNS_SHADER_DIR on the include path
__exported import rng;             // resolved via src/common/shaders on the include path

// ── MLP I/O dimensions (update when switching shaders) ───────────────────────
// For lt2GRD: calcIrradiance takes float3 normal → float3 RGB.
#define MLP_FAN_IN  3
#define MLP_FAN_OUT 3

// ── Push constants ────────────────────────────────────────────────────────────
struct PC
{
    float3 iResolution;
    float4 iMouse;
    float  iTime;
    int    iFrame;
};
static PC pc;

// ╔══════════════════════════════════════════════════════════════════════════╗
// ║  SHADERTOY BEGIN: lt2GRD                                                ║
// ║  https://www.shadertoy.com/view/lt2GRD                                  ║
// ╚══════════════════════════════════════════════════════════════════════════╝

struct SHCoefficients
{
    float3 l00, l1m1, l10, l11, l2m2, l2m1, l20, l21, l22;
};

static const SHCoefficients _520 = {
    float3(0.7953948974609375f,    0.440592288970947265625f,    0.545941174030303955078125f),
    float3(0.3981449902057647705078125f, 0.352691113948822021484375f, 0.60971581935882568359375f),
    float3(-0.342457294464111328125f, -0.18381510674953460693359375f, -0.2715583145618438720703125f),
    float3(-0.2944621145725250244140625f, -0.0560606010258197784423828125f, 0.009519300423562526702880859375f),
    float3(-0.112305097281932830810546875f, -0.0513087995350360870361328125f, -0.123286902904510498046875f),
    float3(-0.2645007073879241943359375f, -0.22579960525035858154296875f, -0.478584706783294677734375f),
    float3(-0.15694439411163330078125f, -0.095470301806926727294921875f, -0.1485053002834320068359375f),
    float3(0.564624726772308349609375f,  0.2161585986614227294921875f,  0.1402643024921417236328125f),
    float3(0.2137441933155059814453125f, -0.0547577999532222747802734375f, -0.306169986724853515625f)
};

static float3 spherePos    = float3(0.0, 1.0, 0.0);
static float3 planePos     = float3(0.0, 0.05, 0.0);
static float  sphereRadius = 1.0;

float raytracePlane(float3 ro, float3 rd, float tmin, float tmax)
{
    float3 p = ro - planePos;
    float t = (-p.y) / rd.y;
    if ((t > tmin) && (t < tmax))
        return t;
    return -1.0f;
}

float raytraceSphere(float3 ro, float3 rd, float tmin, float tmax, float r)
{
    float3 ce = ro - spherePos;
    float b = dot(rd, ce);
    float c = dot(ce, ce) - (r * r);
    float t = (b * b) - c;
    if (t > tmin)
    {
        t = (-b) - sqrt(t);
        if (t < tmax)
            return t;
    }
    return -1.0f;
}

// Analytic irradiance – used for the reference render with known true params.
[Differentiable]
float3 calcIrradiance(no_diff float3 nor, float params[5])
{
    const SHCoefficients c = _520;
    float c1 = params[0], c2 = params[1], c3 = params[2], c4 = params[3], c5 = params[4];
    return (
        c1 * c.l22  * (nor.x * nor.x - nor.y * nor.y) +
        c3 * c.l20  * nor.z * nor.z +
        c4 * c.l00 -
        c5 * c.l20 +
        2.0 * c1 * c.l2m2 * nor.x * nor.y +
        2.0 * c1 * c.l21  * nor.x * nor.z +
        2.0 * c1 * c.l2m1 * nor.y * nor.z +
        2.0 * c2 * c.l11  * nor.x +
        2.0 * c2 * c.l1m1 * nor.y +
        2.0 * c2 * c.l10  * nor.z
    );
}

// Reference mainImage – analytic calcIrradiance with known params.
[Differentiable]
void mainImage(inout float4 fragColor, no_diff float2 fragCoord, float params[5])
{
    float2 p = ((fragCoord * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
    float3 eye = float3(0.0f, 2.0f, 3.0f);
    float2 rot = (float2(0.60000002384185791015625f + (pc.iTime * 0.25f), sin(pc.iTime * 0.5f) * 0.0599999986588954925537109375f)
                  + ((float2(1.0f, 0.0f) * (pc.iMouse.xy - (pc.iResolution.xy * 0.25f))) / pc.iResolution.x.xx))
                 * 6.283100128173828125f;
    float3 _275 = eye; float3 _281 = eye;
    float2 _286 = (_275.yz * cos(rot.y)) + ((_281.zy * sin(rot.y)) * float2(-1.0f, 1.0f));
    eye.y = _286.x; eye.z = _286.y;
    float3 _294 = eye; float3 _300 = eye;
    float2 _305 = (_294.xz * cos(rot.x)) + ((_300.zx * sin(rot.x)) * float2(1.0f, -1.0f));
    eye.x = _305.x; eye.z = _305.y;
    float3 ro = eye;
    float3 ta = float3(0.0f, 1.0f, 0.0f);
    float3 cw = normalize(ta - ro);
    float3 cu = normalize(cross(float3(0.0f, 1.0f, 0.0f), cw));
    float3 cv = normalize(cross(cw, cu));
    float3 rd = mul(normalize(float3(p, 1.0f)), float3x3(float3(cu), float3(cv), float3(cw)));

    float3 col = 0.0f.xxx;
    float  occ = 1.0f;
    float  tmin = 0.1f, tmax = 50.0f;

    float3 param_ro = ro; float3 param_rd = rd;
    float tpla = no_diff raytracePlane(param_ro, param_rd, tmin, tmax);
    float3 nor;
    if (tpla > tmin)
    {
        float3 ppos = ro + (rd * tpla);
        nor = normalize(float3(0.0f, 1.0f, 0.0f) + ppos);
        float3 d = spherePos - ppos;
        float  l = length(d);
        occ = 1.0f - ((dot(nor, d / l.xxx) * (sphereRadius * sphereRadius)) / (l * l));
    }
    float tsph = no_diff raytraceSphere(ro, rd, tmin, tmax, sphereRadius);
    if (tsph > tmin)
    {
        float3 spos = ro + (rd * tsph);
        nor = normalize(spos - spherePos);
        occ = 0.5f + (0.5f * nor.y);
    }
    if ((tpla > tmin) || (tsph > tmin))
    {
        float3 param_9 = nor;
        col = calcIrradiance(param_9, params) * occ;
        if (tsph < tmin)
            col = lerp(col, 0.0f.xxx, (1.0f - exp(((-0.001f) * tpla) * tpla)).xxx);
    }
    fragColor = float4(col, 1.0f);
}

// MLP mainImage – replaces calcIrradiance with model.forward(normal).
// Model must implement rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>.
[Differentiable]
void mainImageMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(
    inout float4 fragColor,
    no_diff float2 fragCoord,
    Model model)
{
    // Camera / ray setup (identical to mainImage; all no_diff since fragCoord is no_diff).
    float2 p = ((fragCoord * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
    float3 eye = float3(0.0f, 2.0f, 3.0f);
    float2 rot = (float2(0.60000002384185791015625f + (pc.iTime * 0.25f), sin(pc.iTime * 0.5f) * 0.0599999986588954925537109375f)
                  + ((float2(1.0f, 0.0f) * (pc.iMouse.xy - (pc.iResolution.xy * 0.25f))) / pc.iResolution.x.xx))
                 * 6.283100128173828125f;
    float3 _275 = eye; float3 _281 = eye;
    float2 _286 = (_275.yz * cos(rot.y)) + ((_281.zy * sin(rot.y)) * float2(-1.0f, 1.0f));
    eye.y = _286.x; eye.z = _286.y;
    float3 _294 = eye; float3 _300 = eye;
    float2 _305 = (_294.xz * cos(rot.x)) + ((_300.zx * sin(rot.x)) * float2(1.0f, -1.0f));
    eye.x = _305.x; eye.z = _305.y;
    float3 ro = eye;
    float3 ta = float3(0.0f, 1.0f, 0.0f);
    float3 cw = normalize(ta - ro);
    float3 cu = normalize(cross(float3(0.0f, 1.0f, 0.0f), cw));
    float3 cv = normalize(cross(cw, cu));
    float3 rd = mul(normalize(float3(p, 1.0f)), float3x3(float3(cu), float3(cv), float3(cw)));

    float3 col = 0.0f.xxx;
    float  occ = 1.0f;
    float  tmin = 0.1f, tmax = 50.0f;

    float tpla = no_diff raytracePlane(ro, rd, tmin, tmax);
    float3 nor;
    if (tpla > tmin)
    {
        float3 ppos = ro + (rd * tpla);
        nor = normalize(float3(0.0f, 1.0f, 0.0f) + ppos);
        float3 d = spherePos - ppos;
        float  l = length(d);
        occ = 1.0f - ((dot(nor, d / l.xxx) * (sphereRadius * sphereRadius)) / (l * l));
    }
    float tsph = no_diff raytraceSphere(ro, rd, tmin, tmax, sphereRadius);
    if (tsph > tmin)
    {
        float3 spos = ro + (rd * tsph);
        nor = normalize(spos - spherePos);
        occ = 0.5f + (0.5f * nor.y);
    }
    if ((tpla > tmin) || (tsph > tmin))
    {
        // ── MLP forward pass ──────────────────────────────────────────────────
        // Convert float3 normal → CoopVec<half, MLP_FAN_IN>, run MLP, convert back.
        var irrCV  = model.forward(rtxns::CoopVecFromVector<half, MLP_FAN_IN>(nor));
        float3 irr = rtxns::VectorFromCoopVec<half, MLP_FAN_OUT>(irrCV);
        col = irr * occ;
        if (tsph < tmin)
            col = lerp(col, 0.0f.xxx, (1.0f - exp(((-0.001f) * tpla) * tpla)).xxx);
    }
    fragColor = float4(col, 1.0f);
}

// ╔══════════════════════════════════════════════════════════════════════════╗
// ║  SHADERTOY END                                                           ║
// ╚══════════════════════════════════════════════════════════════════════════╝

// ── Slangpy entry points ──────────────────────────────────────────────────────

// Reference render using analytic params (no gradient tracking required).
float4 renderImage(no_diff float2 uv,
                   no_diff float3 resolution, no_diff float time,
                   no_diff int frame, no_diff float4 mouse,
                   float params[5])
{
    pc.iResolution = resolution; pc.iTime = time;
    pc.iFrame = frame; pc.iMouse = mouse;
    float4 fragColor;
    mainImage(fragColor, uv * pc.iResolution.xy, params);
    return float4(fragColor.xyz, 1.0f);
}

// MLP render – differentiable w.r.t. model weights.
[Differentiable]
float4 renderImageMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(
    no_diff float2 uv,
    no_diff float3 resolution, no_diff float time,
    no_diff int frame, no_diff float4 mouse,
    Model model)
{
    pc.iResolution = resolution; pc.iTime = time;
    pc.iFrame = frame; pc.iMouse = mouse;
    float4 fragColor;
    mainImageMLP(fragColor, uv * pc.iResolution.xy, model);
    return float4(fragColor.xyz, 1.0f);
}

// Per-pixel squared-error loss between MLP render and reference colour.
// Differentiable w.r.t. model weights only; lossScale = grad_scale / num_pixels.
[Differentiable]
float perPixelLossMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(
    no_diff float2 uv,
    no_diff float3 resolution, no_diff float time,
    no_diff int frame, no_diff float4 mouse,
    Model model,
    no_diff float3 refColor)
{
    float4 rendered = renderImageMLP(uv, resolution, time, frame, mouse, model);
    float3 diff     = rendered.xyz - refColor;
    return dot(diff, diff);
}

// E2E training step – one dispatch per random sample; atomically accumulates weight gradients.
// Each thread picks its own pixel of the reference grid and reads the target colour straight
// from refTex, so the dispatch size is decoupled from the render resolution.
// lossScale is typically grad_scale / num_samples.
void E2ETrainStep<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(
    inout RNG rng,
    float3 resolution, float time, int frame, float4 mouse,
    Model  model,
    Texture2D<float4> refTex,
    float  lossScale)
{
    uint2 dim = uint2(resolution.xy);
    uint2 px  = min(uint2(uint(rng.next_1d() * resolution.x),
                          uint(rng.next_1d() * resolution.y)), dim - 1);

    // Must match build_uv_buffer's mapping, otherwise fragCoord drifts off the reference texel.
    float2 uv = float2(float(px.x) / (resolution.x - 1.0f),
                       1.0f - float(px.y) / (resolution.y - 1.0f));

    float3 refColor = refTex[px].rgb;

    bwd_diff(perPixelLossMLP)(uv, resolution, time, frame, mouse, model, refColor, lossScale);
}

// ── Adam optimizer step ───────────────────────────────────────────────────────
// Mirrors OptimizerStep from training.slang; included here to avoid depending on
// the training_buffer shader package. Call once per parameter element (idx=grid(N)).
struct _RWNDBufferAccessor : optimizers::IBufferAccessor
{
    RWNDBuffer<float, 1> m_buffer;
    __init(RWNDBuffer<float, 1> buf) { m_buffer = buf; }
    float get(uint i)          { return m_buffer[i]; }
    void  set(uint i, float v) { m_buffer[i] = v; }
};

void OptimizerStep(
    RWNDBuffer<float, 1> moments1,
    RWNDBuffer<float, 1> moments2,
    RWNDBuffer<float, 1> paramF,
    RWNDBuffer<half,  1> paramT,
    RWNDBuffer<half,  1> grad,
    uint  idx,
    float learningRate,
    float gradScale,
    int   iteration)
{
    var opt = optimizers::AdamAccessor<_RWNDBufferAccessor>(
        _RWNDBufferAccessor(moments1),
        _RWNDBufferAccessor(moments2),
        learningRate, gradScale);

    float w = paramF[idx];
    float g = (float)grad[idx];
    w = opt.step(w, idx, g, iteration);

    paramF[idx] = w;
    paramT[idx] = (half)w;
    grad[idx]   = 0.0h;
}

// Helper: convert a half parameter buffer to float32 (used to initialise param_float).
float ConvertToFloat(half value) { return (float)value; }
