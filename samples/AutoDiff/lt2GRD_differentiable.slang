// Based on "Spherical Harmonics lighting" by jimmikaelkael (2015)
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

// Generated from Shadertoy render pass 0: type=image, name=

import slangpy;

struct PC
{
    float3 iResolution;
    float4 iMouse;
    float iTime;
    int iFrame;
};
static PC pc;

struct SHCoefficients
{
    float3 l00;
    float3 l1m1;
    float3 l10;
    float3 l11;
    float3 l2m2;
    float3 l2m1;
    float3 l20;
    float3 l21;
    float3 l22;
};

static const SHCoefficients _520 = { 
    float3(0.7953948974609375f, 0.440592288970947265625f, 0.545941174030303955078125f), 
    float3(0.3981449902057647705078125f, 0.352691113948822021484375f, 0.60971581935882568359375f), 
    float3(-0.342457294464111328125f, -0.18381510674953460693359375f, -0.2715583145618438720703125f), 
    float3(-0.2944621145725250244140625f, -0.0560606010258197784423828125f, 0.009519300423562526702880859375f), 
    float3(-0.112305097281932830810546875f, -0.0513087995350360870361328125f, -0.123286902904510498046875f), 
    float3(-0.2645007073879241943359375f, -0.22579960525035858154296875f, -0.478584706783294677734375f), 
    float3(-0.15694439411163330078125f, -0.095470301806926727294921875f, -0.1485053002834320068359375f), 
    float3(0.564624726772308349609375f, 0.2161585986614227294921875f, 0.1402643024921417236328125f), 
    float3(0.2137441933155059814453125f, -0.0547577999532222747802734375f, -0.306169986724853515625f) 
};

static float3 spherePos = float3(0.0, 1.0, 0.0);
static float3 planePos = float3(0.0, 0.05, 0.0);
static float sphereRadius = 1.0;
float raytracePlane(float3 ro, float3 rd, float tmin, float tmax)
{
    float3 p = ro - planePos;
    float t = (-p.y) / rd.y;
    if ((t > tmin) && (t < tmax))
    {
        return t;
    }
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
        {
            return t;
        }
    }
    return -1.0f;
}

[Differentiable]
float3 calcIrradiance(no_diff float3 nor, float params[5])
{
    const SHCoefficients c = _520;
    float c1 = params[0];
    float c2 = params[1];
    float c3 = params[2];
    float c4 = params[3];
    float c5 = params[4];
    return (
        c1 * c.l22 * (nor.x * nor.x - nor.y * nor.y) +
        c3 * c.l20 * nor.z * nor.z +
        c4 * c.l00 -
        c5 * c.l20 +
        2.0 * c1 * c.l2m2 * nor.x * nor.y +
        2.0 * c1 * c.l21 * nor.x * nor.z +
        2.0 * c1 * c.l2m1 * nor.y * nor.z +
        2.0 * c2 * c.l11 * nor.x +
        2.0 * c2 * c.l1m1 * nor.y +
        2.0 * c2 * c.l10 * nor.z
    );
}

[Differentiable]
void mainImage(inout float4 fragColor, no_diff float2 fragCoord, float params[5])
{
    float2 p = ((fragCoord * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
    float3 eye = float3(0.0f, 2.0f, 3.0f);
    float2 rot = (float2(0.60000002384185791015625f + (pc.iTime * 0.25f), sin(pc.iTime * 0.5f) * 0.0599999986588954925537109375f) + ((float2(1.0f, 0.0f) * (pc.iMouse.xy - (pc.iResolution.xy * 0.25f))) / pc.iResolution.x.xx)) * 6.283100128173828125f;
    float3 _275 = eye;
    float3 _281 = eye;
    float2 _286 = (_275.yz * cos(rot.y)) + ((_281.zy * sin(rot.y)) * float2(-1.0f, 1.0f));
    eye.y = _286.x;
    eye.z = _286.y;
    float3 _294 = eye;
    float3 _300 = eye;
    float2 _305 = (_294.xz * cos(rot.x)) + ((_300.zx * sin(rot.x)) * float2(1.0f, -1.0f));
    eye.x = _305.x;
    eye.z = _305.y;
    float3 ro = eye;
    float3 ta = float3(0.0f, 1.0f, 0.0f);
    float3 cw = normalize(ta - ro);
    float3 cu = normalize(cross(float3(0.0f, 1.0f, 0.0f), cw));
    float3 cv = normalize(cross(cw, cu));
    float3x3 cam = float3x3(float3(cu), float3(cv), float3(cw));
    float3 rd = mul(normalize(float3(p, 1.0f)), cam);
    float3 col = 0.0f.xxx;
    float occ = 1.0f;
    float tmin = 0.100000001490116119384765625f;
    float tmax = 50.0f;
    float3 param = ro;
    float3 param_1 = rd;
    float param_2 = tmin;
    float param_3 = tmax;
    float tpla = no_diff raytracePlane(param, param_1, param_2, param_3);
    float3 nor;
    if (tpla > tmin)
    {
        float3 ppos = ro + (rd * tpla);
        nor = normalize(float3(0.0f, 1.0f, 0.0f) + ppos);
        float3 d = spherePos - ppos;
        float l = length(d);
        occ = 1.0f - ((dot(nor, d / l.xxx) * (sphereRadius * sphereRadius)) / (l * l));
    }
    float3 param_4 = ro;
    float3 param_5 = rd;
    float param_6 = tmin;
    float param_7 = tmax;
    float param_8 = sphereRadius;
    float tsph = no_diff raytraceSphere(param_4, param_5, param_6, param_7, param_8);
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
        {
            col = lerp(col, 0.0f.xxx, (1.0f - exp(((-0.001000000047497451305389404296875f) * tpla) * tpla)).xxx);
        }
    }
    fragColor = float4(col, 1.0f);
}

// slangpy compute entry point (forward pass)
[Differentiable]
float4 renderImage(no_diff float2 uv, no_diff float3 resolution, no_diff float time, no_diff int frame, no_diff float4 mouse, float params[5]) {
    pc.iResolution = resolution;
    pc.iFrame = frame;
    pc.iMouse = mouse;
    pc.iTime = time;

    float4 fragColor;
    float2 fragCoord = uv * pc.iResolution.xy;
    mainImage(fragColor, fragCoord, params);
    return float4(fragColor.xyz, 1.0f);
}

[Differentiable]
float perPixelSquaredError(no_diff float2 uv, no_diff float3 resolution, no_diff float time, no_diff int frame, no_diff float4 mouse, float params[5], no_diff float3 targetColor) {
    float4 renderedColor = renderImage(uv, resolution, time, frame, mouse, params);
    float3 diff = renderedColor.xyz - targetColor;
    return dot(diff, diff);
}

// slangpy compute entry point (backward pass)
float3x2 perPixelGradient(float2 uv, float3 resolution, float time, int frame, float4 mouse, float params[5], float3 targetColor) {
    var dpParams = diffPair(params, { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f });
    bwd_diff(perPixelSquaredError)(uv, resolution, time, frame, mouse, dpParams, targetColor, 1.0f);
    return float3x2(
        float2(dpParams.d[0], dpParams.d[1]), 
        float2(dpParams.d[2], dpParams.d[3]),
        float2(dpParams.d[4], 0.0f)
    );
}
