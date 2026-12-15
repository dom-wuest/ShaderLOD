// The section between "SHADERTOY BEGIN" and "SHADERTOY END" is based on "Raymarching - Primitives" by Inigo Quilez
// https://www.shadertoy.com/view/Xds3zN
// Converted from GLSL to Slang and modified for this project. The original
// code is licensed under the MIT License reproduced below.
//
// The MIT License
// Copyright © 2013 Inigo Quilez
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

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
// For Xds3zN: sdSphere takes float3 p, float s → float distance.
#define MLP_FAN_IN  4
#define MLP_FAN_OUT 1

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
// ║  SHADERTOY BEGIN: Xds3zN                                                ║
// ║  https://www.shadertoy.com/view/Xds3zN                                  ║
// ╚══════════════════════════════════════════════════════════════════════════╝

float3x3 setCamera(float3 ro, float3 ta, float cr)
{
    float3 cw = normalize(ta - ro);
    float3 cp = float3(sin(cr), cos(cr), 0.0f);
    float3 cu = normalize(cross(cw, cp));
    float3 cv = cross(cu, cw);
    return float3x3(float3(cu), float3(cv), float3(cw));
}

float2 iBox(float3 ro, float3 rd, float3 rad)
{
    float3 m = 1.0f.xxx / rd;
    float3 n = m * ro;
    float3 k = abs(m) * rad;
    float3 t1 = (-n) - k;
    float3 t2 = (-n) + k;
    return float2(max(max(t1.x, t1.y), t1.z), min(min(t2.x, t2.y), t2.z));
}

float sdBox(float3 p, float3 b)
{
    float3 d = abs(p) - b;
    return min(max(d.x, max(d.y, d.z)), 0.0f) + length(max(d, 0.0f.xxx));
}

[Differentiable]
float sdSphere(float3 p, float s)
{
    return length(p) - s;
}

[Differentiable]
float2 opU(float2 d1, float2 d2)
{
    bool2 _1728 = (d1.x < d2.x).xx;
    return float2(_1728.x ? d1.x : d2.x, _1728.y ? d1.y : d2.y);
}

float ndot(float2 a, float2 b)
{
    return (a.x * b.x) - (a.y * b.y);
}

float sdRhombus(inout float3 p, float la, float lb, float h, float ra)
{
    p = abs(p);
    float2 b = float2(la, lb);
    float2 param = b;
    float2 param_1 = b - (p.xz * 2.0f);
    float f = clamp(ndot(param, param_1) / dot(b, b), -1.0f, 1.0f);
    float2 q = float2((length(p.xz - ((b * 0.5f) * float2(1.0f - f, 1.0f + f))) * sign(((p.x * b.y) + (p.z * b.x)) - (b.x * b.y))) - ra, p.y - h);
    return min(max(q.x, q.y), 0.0f) + length(max(q, 0.0f.xx));
}

float sdCappedTorus(inout float3 p, float2 sc, float ra, float rb)
{
    p.x = abs(p.x);
    float _398;
    if ((sc.y * p.x) > (sc.x * p.y))
    {
        _398 = dot(p.xy, sc);
    }
    else
    {
        _398 = length(p.xy);
    }
    float k = _398;
    return sqrt((dot(p, p) + (ra * ra)) - ((2.0f * ra) * k)) - rb;
}

float sdBoxFrame(inout float3 p, float3 b, float e)
{
    p = abs(p) - b;
    float3 q = abs(p + e.xxx) - e.xxx;
    return min(min(length(max(float3(p.x, q.y, q.z), 0.0f.xxx)) + min(max(p.x, max(q.y, q.z)), 0.0f), length(max(float3(q.x, p.y, q.z), 0.0f.xxx)) + min(max(q.x, max(p.y, q.z)), 0.0f)), length(max(float3(q.x, q.y, p.z), 0.0f.xxx)) + min(max(q.x, max(q.y, p.z)), 0.0f));
}

float sdCone(float3 p, float2 c, float h)
{
    float2 q = (float2(c.x, -c.y) * h) / c.y.xx;
    float2 w = float2(length(p.xz), p.y);
    float2 a = w - (q * clamp(dot(w, q) / dot(q, q), 0.0f, 1.0f));
    float2 b = w - (q * float2(clamp(w.x / q.x, 0.0f, 1.0f), 1.0f));
    float k = sign(q.y);
    float d = min(dot(a, a), dot(b, b));
    float s = max(k * ((w.x * q.y) - (w.y * q.x)), k * (w.y - q.y));
    return sqrt(d) * sign(s);
}

float dot2(float2 v)
{
    return dot(v, v);
}

float sdCappedCone(float3 p, float h, float r1, float r2)
{
    float2 q = float2(length(p.xz), p.y);
    float2 k1 = float2(r2, h);
    float2 k2 = float2(r2 - r1, 2.0f * h);
    float2 ca = float2(q.x - min(q.x, (q.y < 0.0f) ? r1 : r2), abs(q.y) - h);
    float2 param = k2;
    float2 cb = (q - k1) + (k2 * clamp(dot(k1 - q, k2) / dot2(param), 0.0f, 1.0f));
    bool _1117 = cb.x < 0.0f;
    bool _1123;
    if (_1117)
    {
        _1123 = ca.y < 0.0f;
    }
    else
    {
        _1123 = _1117;
    }
    float s = _1123 ? (-1.0f) : 1.0f;
    float2 param_1 = ca;
    float2 param_2 = cb;
    return s * sqrt(min(dot2(param_1), dot2(param_2)));
}

float sdSolidAngle(float3 pos, float2 c, float ra)
{
    float2 p = float2(length(pos.xz), pos.y);
    float l = length(p) - ra;
    float m = length(p - (c * clamp(dot(p, c), 0.0f, ra)));
    return max(l, m * sign((c.y * p.x) - (c.x * p.y)));
}

float sdTorus(float3 p, float2 t)
{
    return length(float2(length(p.xz) - t.x, p.y)) - t.y;
}

float sdCapsule(float3 p, float3 a, float3 b, float r)
{
    float3 pa = p - a;
    float3 ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0f, 1.0f);
    return length(pa - (ba * h)) - r;
}

float sdCylinder(float3 p, float2 h)
{
    float2 d = abs(float2(length(p.xz), p.y)) - h;
    return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f.xx));
}

float sdHexPrism(inout float3 p, float2 h)
{
    float3 q = abs(p);
    p = abs(p);
    float3 _436 = p;
    float3 _442 = p;
    float2 _444 = _442.xy - (float2(-0.866025388240814208984375f, 0.5f) * (2.0f * min(dot(float2(-0.866025388240814208984375f, 0.5f), _436.xy), 0.0f)));
    p.x = _444.x;
    p.y = _444.y;
    float2 d = float2(length(p.xy - float2(clamp(p.x, (-0.57735002040863037109375f) * h.x, 0.57735002040863037109375f * h.x), h.x)) * sign(p.y - h.x), p.z - h.y);
    return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f.xx));
}

float sdPyramid(inout float3 p, float h)
{
    float m2 = (h * h) + 0.25f;
    float3 _1374 = p;
    float2 _1376 = abs(_1374.xz);
    p.x = _1376.x;
    p.z = _1376.y;
    float2 _1386;
    if (p.z > p.x)
    {
        _1386 = p.zx;
    }
    else
    {
        _1386 = p.xz;
    }
    p.x = _1386.x;
    p.z = _1386.y;
    float3 _1399 = p;
    float2 _1402 = _1399.xz - 0.5f.xx;
    p.x = _1402.x;
    p.z = _1402.y;
    float3 q = float3(p.z, (h * p.y) - (0.5f * p.x), (h * p.x) + (0.5f * p.y));
    float s = max(-q.x, 0.0f);
    float t = clamp((q.y - (0.5f * p.z)) / (m2 + 0.25f), 0.0f, 1.0f);
    float a = ((m2 * (q.x + s)) * (q.x + s)) + (q.y * q.y);
    float b = ((m2 * (q.x + (0.5f * t))) * (q.x + (0.5f * t))) + ((q.y - (m2 * t)) * (q.y - (m2 * t)));
    float _1503;
    if (min(q.y, ((-q.x) * m2) - (q.y * 0.5f)) > 0.0f)
    {
        _1503 = 0.0f;
    }
    else
    {
        _1503 = min(a, b);
    }
    float d2 = _1503;
    return sqrt((d2 + (q.z * q.z)) / m2) * sign(max(q.z, -p.y));
}

float sdOctahedron(inout float3 p, float s)
{
    p = abs(p);
    float m = ((p.x + p.y) + p.z) - s;
    float3 q;
    if ((3.0f * p.x) < m)
    {
        q = p;
    }
    else
    {
        if ((3.0f * p.y) < m)
        {
            q = p.yzx;
        }
        else
        {
            if ((3.0f * p.z) < m)
            {
                q = p.zxy;
            }
            else
            {
                return m * 0.57735025882720947265625f;
            }
        }
    }
    float k = clamp(0.5f * ((q.z - q.y) + s), 0.0f, s);
    return length(float3(q.x, (q.y - s) + k, q.z - k));
}

float sdTriPrism(inout float3 p, inout float2 h)
{
    h.x *= 0.866025388240814208984375f;
    float3 _782 = p;
    float2 _785 = _782.xy / h.x.xx;
    p.x = _785.x;
    p.y = _785.y;
    p.x = abs(p.x) - 1.0f;
    p.y += 0.57735025882720947265625f;
    if ((p.x + (1.73205077648162841796875f * p.y)) > 0.0f)
    {
        float _811 = p.x;
        float _813 = p.y;
        float _818 = p.x;
        float _821 = p.y;
        float2 _825 = float2(_811 - (1.73205077648162841796875f * _813), ((-1.73205077648162841796875f) * _818) - _821) / 2.0f.xx;
        p.x = _825.x;
        p.y = _825.y;
    }
    p.x -= clamp(p.x, -2.0f, 0.0f);
    float d1 = (length(p.xy) * sign(-p.y)) * h.x;
    float d2 = abs(p.z) - h.y;
    return length(max(float2(d1, d2), 0.0f.xx)) + min(max(d1, d2), 0.0f);
}

float sdEllipsoid(float3 p, float3 r)
{
    float k0 = length(p / r);
    float k1 = length(p / (r * r));
    return (k0 * (k0 - 1.0f)) / k1;
}

float sdHorseshoe(inout float3 p, float2 c, float r, float le, float2 w)
{
    p.x = abs(p.x);
    float l = length(p.xy);
    float3 _1625 = p;
    float2 _1627 = mul(_1625.xy, float2x2(float2(-c.x, c.y), float2(c.y, c.x)));
    p.x = _1627.x;
    p.y = _1627.y;
    bool _1634 = p.y > 0.0f;
    bool _1641;
    if (!_1634)
    {
        _1641 = p.x > 0.0f;
    }
    else
    {
        _1641 = _1634;
    }
    float _1642;
    if (_1641)
    {
        _1642 = p.x;
    }
    else
    {
        _1642 = l * sign(-c.x);
    }
    float _1658;
    if (p.x > 0.0f)
    {
        _1658 = p.y;
    }
    else
    {
        _1658 = l;
    }
    float2 _1666 = float2(_1642, _1658);
    p.x = _1666.x;
    p.y = _1666.y;
    float _1672 = p.x;
    float _1674 = p.y;
    float2 _1681 = float2(_1672, abs(_1674 - r)) - float2(le, 0.0f);
    p.x = _1681.x;
    p.y = _1681.y;
    float2 q = float2(length(max(p.xy, 0.0f.xx)) + min(0.0f, max(p.x, p.y)), p.z);
    float2 d = abs(q) - w;
    return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f.xx));
}

float sdOctogonPrism(inout float3 p, float r, float h)
{
    p = abs(p);
    float3 _499 = p;
    float3 _505 = p;
    float2 _507 = _505.xy - (float2(-0.92387950420379638671875f, 0.3826834261417388916015625f) * (2.0f * min(dot(float2(-0.92387950420379638671875f, 0.3826834261417388916015625f), _499.xy), 0.0f)));
    p.x = _507.x;
    p.y = _507.y;
    float3 _514 = p;
    float3 _520 = p;
    float2 _522 = _520.xy - (float2(0.92387950420379638671875f, 0.3826834261417388916015625f) * (2.0f * min(dot(float2(0.92387950420379638671875f, 0.3826834261417388916015625f), _514.xy), 0.0f)));
    p.x = _522.x;
    p.y = _522.y;
    float _528 = p.x;
    float3 _538 = p;
    float2 _540 = _538.xy - float2(clamp(_528, (-0.4142135679721832275390625f) * r, 0.4142135679721832275390625f * r), r);
    p.x = _540.x;
    p.y = _540.y;
    float2 d = float2(length(p.xy) * sign(p.y), p.z - h);
    return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f.xx));
}

float sdCylinder(float3 p, float3 a, float3 b, float r)
{
    float3 pa = p - a;
    float3 ba = b - a;
    float baba = dot(ba, ba);
    float paba = dot(pa, ba);
    float x = length((pa * baba) - (ba * paba)) - (r * baba);
    float y = abs(paba - (baba * 0.5f)) - (baba * 0.5f);
    float x2 = x * x;
    float y2 = (y * y) * baba;
    float _946;
    if (max(x, y) < 0.0f)
    {
        _946 = -min(x2, y2);
    }
    else
    {
        _946 = ((x > 0.0f) ? x2 : 0.0f) + ((y > 0.0f) ? y2 : 0.0f);
    }
    float d = _946;
    return (sign(d) * sqrt(abs(d))) / baba;
}

float sdCappedCone(float3 p, float3 a, float3 b, float ra, float rb)
{
    float rba = rb - ra;
    float baba = dot(b - a, b - a);
    float papa = dot(p - a, p - a);
    float paba = dot(p - a, b - a) / baba;
    float x = sqrt(papa - ((paba * paba) * baba));
    float cax = max(0.0f, x - ((paba < 0.5f) ? ra : rb));
    float cay = abs(paba - 0.5f) - 0.5f;
    float k = (rba * rba) + baba;
    float f = clamp(((rba * (x - ra)) + (paba * baba)) / k, 0.0f, 1.0f);
    float cbx = (x - ra) - (f * rba);
    float cby = paba - f;
    float s = ((cbx < 0.0f) && (cay < 0.0f)) ? (-1.0f) : 1.0f;
    return s * sqrt(min((cax * cax) + ((cay * cay) * baba), (cbx * cbx) + ((cby * cby) * baba)));
}

float dot2(float3 v)
{
    return dot(v, v);
}

float sdRoundCone(float3 p, float3 a, float3 b, float r1, float r2)
{
    float3 ba = b - a;
    float l2 = dot(ba, ba);
    float rr = r1 - r2;
    float a2 = l2 - (rr * rr);
    float il2 = 1.0f / l2;
    float3 pa = p - a;
    float y = dot(pa, ba);
    float z = y - l2;
    float3 param = (pa * l2) - (ba * y);
    float x2 = dot2(param);
    float y2 = (y * y) * l2;
    float z2 = (z * z) * l2;
    float k = ((sign(rr) * rr) * rr) * x2;
    if (((sign(z) * a2) * z2) > k)
    {
        return (sqrt(x2 + z2) * il2) - r2;
    }
    if (((sign(y) * a2) * y2) < k)
    {
        return (sqrt(x2 + y2) * il2) - r1;
    }
    return ((sqrt((x2 * a2) * il2) + (y * rr)) * il2) - r1;
}

float sdRoundCone(float3 p, float r1, float r2, float h)
{
    float2 q = float2(length(p.xz), p.y);
    float b = (r1 - r2) / h;
    float a = sqrt(1.0f - (b * b));
    float k = dot(q, float2(-b, a));
    if (k < 0.0f)
    {
        return length(q) - r1;
    }
    if (k > (a * h))
    {
        return length(q - float2(0.0f, h)) - r2;
    }
    return dot(q, float2(a, b)) - r1;
}

[Differentiable]
float2 map(no_diff float3 pos, float params[4])
{
    float2 res = float2(pos.y, 0.0f);
    float3 param = pos - float3(-2.0f, 0.300000011920928955078125f, 0.25f);
    float3 param_1 = float3(0.300000011920928955078125f, 0.300000011920928955078125f, 1.0f);
    if (no_diff sdBox(param, param_1) < res.x)
    {
        float3 param_2 = pos - float3(params[0], params[1], params[2]);
        float param_3 = params[3];
        float2 param_4 = res;
        float2 param_5 = float2(sdSphere(param_2, param_3), 26.8999996185302734375f);
        res = opU(param_4, param_5);
        float3 param_6 = (pos - float3(-2.0f, 0.25f, 1.0f)).xzy;
        float param_7 = 0.1500000059604644775390625f;
        float param_8 = 0.25f;
        float param_9 = 0.039999999105930328369140625f;
        float param_10 = 0.07999999821186065673828125f;
        float _1773 = no_diff sdRhombus(param_6, param_7, param_8, param_9, param_10);
        float2 param_11 = res;
        float2 param_12 = float2(_1773, 17.0f);
        res = opU(param_11, param_12);
    }
    float3 param_13 = pos - float3(0.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_14 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (no_diff sdBox(param_13, param_14) < res.x)
    {
        float3 param_15 = (pos - float3(0.0f, 0.300000011920928955078125f, 1.0f)) * float3(1.0f, -1.0f, 1.0f);
        float2 param_16 = float2(0.86602497100830078125f, -0.5f);
        float param_17 = 0.25f;
        float param_18 = 0.0500000007450580596923828125f;
        float _1807 = no_diff sdCappedTorus(param_15, param_16, param_17, param_18);
        float2 param_19 = res;
        float2 param_20 = float2(_1807, 25.0f);
        res = opU(param_19, param_20);
        float3 param_21 = pos - float3(0.0f, 0.25f, 0.0f);
        float3 param_22 = float3(0.300000011920928955078125f, 0.25f, 0.20000000298023223876953125f);
        float param_23 = 0.02500000037252902984619140625f;
        float _1823 = no_diff sdBoxFrame(param_21, param_22, param_23);
        float2 param_24 = res;
        float2 param_25 = float2(_1823, 16.8999996185302734375f);
        res = opU(param_24, param_25);
        float3 param_26 = pos - float3(0.0f, 0.449999988079071044921875f, -1.0f);
        float2 param_27 = float2(0.60000002384185791015625f, 0.800000011920928955078125f);
        float param_28 = 0.449999988079071044921875f;
        float2 param_29 = res;
        float2 param_30 = float2(no_diff sdCone(param_26, param_27, param_28), 55.0f);
        res = opU(param_29, param_30);
        float3 param_31 = pos - float3(0.0f, 0.25f, -2.0f);
        float param_32 = 0.25f;
        float param_33 = 0.25f;
        float param_34 = 0.100000001490116119384765625f;
        float2 param_35 = res;
        float2 param_36 = float2(no_diff sdCappedCone(param_31, param_32, param_33, param_34), 13.6700000762939453125f);
        res = opU(param_35, param_36);
        float3 param_37 = pos - float3(0.0f, 0.0f, -3.0f);
        float2 param_38 = float2(0.60000002384185791015625f, 0.800000011920928955078125f);
        float param_39 = 0.4000000059604644775390625f;
        float2 param_40 = res;
        float2 param_41 = float2(no_diff sdSolidAngle(param_37, param_38, param_39), 49.130001068115234375f);
        res = opU(param_40, param_41);
    }
    float3 param_42 = pos - float3(1.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_43 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (no_diff sdBox(param_42, param_43) < res.x)
    {
        float3 param_44 = (pos - float3(1.0f, 0.300000011920928955078125f, 1.0f)).xzy;
        float2 param_45 = float2(0.25f, 0.0500000007450580596923828125f);
        float2 param_46 = res;
        float2 param_47 = float2(no_diff sdTorus(param_44, param_45), 7.099999904632568359375f);
        res = opU(param_46, param_47);
        float3 param_48 = pos - float3(1.0f, 0.25f, 0.0f);
        float3 param_49 = float3(0.300000011920928955078125f, 0.25f, 0.100000001490116119384765625f);
        float2 param_50 = res;
        float2 param_51 = float2(no_diff sdBox(param_48, param_49), 3.0f);
        res = opU(param_50, param_51);
        float3 param_52 = pos - float3(1.0f, 0.0f, -1.0f);
        float3 param_53 = float3(-0.100000001490116119384765625f, 0.100000001490116119384765625f, -0.100000001490116119384765625f);
        float3 param_54 = float3(0.20000000298023223876953125f, 0.4000000059604644775390625f, 0.20000000298023223876953125f);
        float param_55 = 0.100000001490116119384765625f;
        float2 param_56 = res;
        float2 param_57 = float2(no_diff sdCapsule(param_52, param_53, param_54, param_55), 31.8999996185302734375f);
        res = opU(param_56, param_57);
        float3 param_58 = pos - float3(1.0f, 0.25f, -2.0f);
        float2 param_59 = float2(0.1500000059604644775390625f, 0.25f);
        float2 param_60 = res;
        float2 param_61 = float2(no_diff sdCylinder(param_58, param_59), 8.0f);
        res = opU(param_60, param_61);
        float3 param_62 = pos - float3(1.0f, 0.20000000298023223876953125f, -3.0f);
        float2 param_63 = float2(0.20000000298023223876953125f, 0.0500000007450580596923828125f);
        float _1950 = no_diff sdHexPrism(param_62, param_63);
        float2 param_64 = res;
        float2 param_65 = float2(_1950, 18.3999996185302734375f);
        res = opU(param_64, param_65);
    }
    float3 param_66 = pos - float3(-1.0f, 0.3499999940395355224609375f, -1.0f);
    float3 param_67 = float3(0.3499999940395355224609375f, 0.3499999940395355224609375f, 2.5f);
    if (no_diff sdBox(param_66, param_67) < res.x)
    {
        float3 param_68 = pos - float3(-1.0f, -0.60000002384185791015625f, -3.0f);
        float param_69 = 1.0f;
        float _1975 = no_diff sdPyramid(param_68, param_69);
        float2 param_70 = res;
        float2 param_71 = float2(_1975, 13.56000041961669921875f);
        res = opU(param_70, param_71);
        float3 param_72 = pos - float3(-1.0f, 0.1500000059604644775390625f, -2.0f);
        float param_73 = 0.3499999940395355224609375f;
        float _1987 = no_diff sdOctahedron(param_72, param_73);
        float2 param_74 = res;
        float2 param_75 = float2(_1987, 23.5599994659423828125f);
        res = opU(param_74, param_75);
        float3 param_76 = pos - float3(-1.0f, 0.1500000059604644775390625f, -1.0f);
        float2 param_77 = float2(0.300000011920928955078125f, 0.0500000007450580596923828125f);
        float _2000 = no_diff sdTriPrism(param_76, param_77);
        float2 param_78 = res;
        float2 param_79 = float2(_2000, 43.5f);
        res = opU(param_78, param_79);
        float3 param_80 = pos - float3(-1.0f, 0.25f, 0.0f);
        float3 param_81 = float3(0.20000000298023223876953125f, 0.25f, 0.0500000007450580596923828125f);
        float2 param_82 = res;
        float2 param_83 = float2(no_diff sdEllipsoid(param_80, param_81), 43.1699981689453125f);
        res = opU(param_82, param_83);
        float3 param_84 = pos - float3(-1.0f, 0.25f, 1.0f);
        float2 param_85 = float2(0.2674988210201263427734375f, 0.963558197021484375f);
        float param_86 = 0.20000000298023223876953125f;
        float param_87 = 0.300000011920928955078125f;
        float2 param_88 = float2(0.02999999932944774627685546875f, 0.07999999821186065673828125f);
        float _2033 = no_diff sdHorseshoe(param_84, param_85, param_86, param_87, param_88);
        float2 param_89 = res;
        float2 param_90 = float2(_2033, 11.5f);
        res = opU(param_89, param_90);
    }
    float3 param_91 = pos - float3(2.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_92 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (no_diff sdBox(param_91, param_92) < res.x)
    {
        float3 param_93 = pos - float3(2.0f, 0.20000000298023223876953125f, -3.0f);
        float param_94 = 0.20000000298023223876953125f;
        float param_95 = 0.0500000007450580596923828125f;
        float _2057 = no_diff sdOctogonPrism(param_93, param_94, param_95);
        float2 param_96 = res;
        float2 param_97 = float2(_2057, 51.799999237060546875f);
        res = opU(param_96, param_97);
        float3 param_98 = pos - float3(2.0f, 0.14000000059604644775390625f, -2.0f);
        float3 param_99 = float3(0.100000001490116119384765625f, -0.100000001490116119384765625f, 0.0f);
        float3 param_100 = float3(-0.20000000298023223876953125f, 0.3499999940395355224609375f, 0.100000001490116119384765625f);
        float param_101 = 0.07999999821186065673828125f;
        float2 param_102 = res;
        float2 param_103 = float2(no_diff sdCylinder(param_98, param_99, param_100, param_101), 31.200000762939453125f);
        res = opU(param_102, param_103);
        float3 param_104 = pos - float3(2.0f, 0.0900000035762786865234375f, -1.0f);
        float3 param_105 = float3(0.100000001490116119384765625f, 0.0f, 0.0f);
        float3 param_106 = float3(-0.20000000298023223876953125f, 0.4000000059604644775390625f, 0.100000001490116119384765625f);
        float param_107 = 0.1500000059604644775390625f;
        float param_108 = 0.0500000007450580596923828125f;
        float2 param_109 = res;
        float2 param_110 = float2(no_diff sdCappedCone(param_104, param_105, param_106, param_107, param_108), 46.09999847412109375f);
        res = opU(param_109, param_110);
        float3 param_111 = pos - float3(2.0f, 0.1500000059604644775390625f, 0.0f);
        float3 param_112 = float3(0.100000001490116119384765625f, 0.0f, 0.0f);
        float3 param_113 = float3(-0.100000001490116119384765625f, 0.3499999940395355224609375f, 0.100000001490116119384765625f);
        float param_114 = 0.1500000059604644775390625f;
        float param_115 = 0.0500000007450580596923828125f;
        float2 param_116 = res;
        float2 param_117 = float2(no_diff sdRoundCone(param_111, param_112, param_113, param_114, param_115), 51.700000762939453125f);
        res = opU(param_116, param_117);
        float3 param_118 = pos - float3(2.0f, 0.20000000298023223876953125f, 1.0f);
        float param_119 = 0.20000000298023223876953125f;
        float param_120 = 0.100000001490116119384765625f;
        float param_121 = 0.300000011920928955078125f;
        float2 param_122 = res;
        float2 param_123 = float2(no_diff sdRoundCone(param_118, param_119, param_120, param_121), 37.0f);
        res = opU(param_122, param_123);
    }
    return res;
}

// params is no_diff throughout the MLP chain: only the model weights are being
// differentiated here.  It is threaded through rather than hardcoded so it cannot
// desync from the TRUE_PARAMS the reference image is rendered with.
[Differentiable]
float2 mapMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(no_diff float3 pos, no_diff float params[4], Model model)
{
    float2 res = float2(pos.y, 0.0f);
    float3 param = pos - float3(-2.0f, 0.300000011920928955078125f, 0.25f);
    float3 param_1 = float3(0.300000011920928955078125f, 0.300000011920928955078125f, 1.0f);
    if (no_diff sdBox(param, param_1) < res.x)
    {
        float3 param_2 = pos - float3(params[0], params[1], params[2]);
        float param_3 = params[3];
        float2 param_4 = res;

        // inference replaces sdSphere(param_2, param_3) with the output of the MLP
        var mlp_input = rtxns::CoopVecFromArray<half, MLP_FAN_IN>( {
            half(param_2.x),
            half(param_2.y),
            half(param_2.z),
            half(param_3)
        });
        var dist = model.forward(mlp_input);
        let mlp_output = rtxns::VectorFromCoopVec<half, MLP_FAN_OUT>(dist);


        float2 param_5 = float2(mlp_output.x, 26.8999996185302734375f);
        res = opU(param_4, param_5);
        float3 param_6 = (pos - float3(-2.0f, 0.25f, 1.0f)).xzy;
        float param_7 = 0.1500000059604644775390625f;
        float param_8 = 0.25f;
        float param_9 = 0.039999999105930328369140625f;
        float param_10 = 0.07999999821186065673828125f;
        float _1773 = no_diff sdRhombus(param_6, param_7, param_8, param_9, param_10);
        float2 param_11 = res;
        float2 param_12 = float2(_1773, 17.0f);
        res = opU(param_11, param_12);
    }
    float3 param_13 = pos - float3(0.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_14 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (no_diff sdBox(param_13, param_14) < res.x)
    {
        float3 param_15 = (pos - float3(0.0f, 0.300000011920928955078125f, 1.0f)) * float3(1.0f, -1.0f, 1.0f);
        float2 param_16 = float2(0.86602497100830078125f, -0.5f);
        float param_17 = 0.25f;
        float param_18 = 0.0500000007450580596923828125f;
        float _1807 = no_diff sdCappedTorus(param_15, param_16, param_17, param_18);
        float2 param_19 = res;
        float2 param_20 = float2(_1807, 25.0f);
        res = opU(param_19, param_20);
        float3 param_21 = pos - float3(0.0f, 0.25f, 0.0f);
        float3 param_22 = float3(0.300000011920928955078125f, 0.25f, 0.20000000298023223876953125f);
        float param_23 = 0.02500000037252902984619140625f;
        float _1823 = no_diff sdBoxFrame(param_21, param_22, param_23);
        float2 param_24 = res;
        float2 param_25 = float2(_1823, 16.8999996185302734375f);
        res = opU(param_24, param_25);
        float3 param_26 = pos - float3(0.0f, 0.449999988079071044921875f, -1.0f);
        float2 param_27 = float2(0.60000002384185791015625f, 0.800000011920928955078125f);
        float param_28 = 0.449999988079071044921875f;
        float2 param_29 = res;
        float2 param_30 = float2(no_diff sdCone(param_26, param_27, param_28), 55.0f);
        res = opU(param_29, param_30);
        float3 param_31 = pos - float3(0.0f, 0.25f, -2.0f);
        float param_32 = 0.25f;
        float param_33 = 0.25f;
        float param_34 = 0.100000001490116119384765625f;
        float2 param_35 = res;
        float2 param_36 = float2(no_diff sdCappedCone(param_31, param_32, param_33, param_34), 13.6700000762939453125f);
        res = opU(param_35, param_36);
        float3 param_37 = pos - float3(0.0f, 0.0f, -3.0f);
        float2 param_38 = float2(0.60000002384185791015625f, 0.800000011920928955078125f);
        float param_39 = 0.4000000059604644775390625f;
        float2 param_40 = res;
        float2 param_41 = float2(no_diff sdSolidAngle(param_37, param_38, param_39), 49.130001068115234375f);
        res = opU(param_40, param_41);
    }
    float3 param_42 = pos - float3(1.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_43 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (no_diff sdBox(param_42, param_43) < res.x)
    {
        float3 param_44 = (pos - float3(1.0f, 0.300000011920928955078125f, 1.0f)).xzy;
        float2 param_45 = float2(0.25f, 0.0500000007450580596923828125f);
        float2 param_46 = res;
        float2 param_47 = float2(no_diff sdTorus(param_44, param_45), 7.099999904632568359375f);
        res = opU(param_46, param_47);
        float3 param_48 = pos - float3(1.0f, 0.25f, 0.0f);
        float3 param_49 = float3(0.300000011920928955078125f, 0.25f, 0.100000001490116119384765625f);
        float2 param_50 = res;
        float2 param_51 = float2(no_diff sdBox(param_48, param_49), 3.0f);
        res = opU(param_50, param_51);
        float3 param_52 = pos - float3(1.0f, 0.0f, -1.0f);
        float3 param_53 = float3(-0.100000001490116119384765625f, 0.100000001490116119384765625f, -0.100000001490116119384765625f);
        float3 param_54 = float3(0.20000000298023223876953125f, 0.4000000059604644775390625f, 0.20000000298023223876953125f);
        float param_55 = 0.100000001490116119384765625f;
        float2 param_56 = res;
        float2 param_57 = float2(no_diff sdCapsule(param_52, param_53, param_54, param_55), 31.8999996185302734375f);
        res = opU(param_56, param_57);
        float3 param_58 = pos - float3(1.0f, 0.25f, -2.0f);
        float2 param_59 = float2(0.1500000059604644775390625f, 0.25f);
        float2 param_60 = res;
        float2 param_61 = float2(no_diff sdCylinder(param_58, param_59), 8.0f);
        res = opU(param_60, param_61);
        float3 param_62 = pos - float3(1.0f, 0.20000000298023223876953125f, -3.0f);
        float2 param_63 = float2(0.20000000298023223876953125f, 0.0500000007450580596923828125f);
        float _1950 = no_diff sdHexPrism(param_62, param_63);
        float2 param_64 = res;
        float2 param_65 = float2(_1950, 18.3999996185302734375f);
        res = opU(param_64, param_65);
    }
    float3 param_66 = pos - float3(-1.0f, 0.3499999940395355224609375f, -1.0f);
    float3 param_67 = float3(0.3499999940395355224609375f, 0.3499999940395355224609375f, 2.5f);
    if (no_diff sdBox(param_66, param_67) < res.x)
    {
        float3 param_68 = pos - float3(-1.0f, -0.60000002384185791015625f, -3.0f);
        float param_69 = 1.0f;
        float _1975 = no_diff sdPyramid(param_68, param_69);
        float2 param_70 = res;
        float2 param_71 = float2(_1975, 13.56000041961669921875f);
        res = opU(param_70, param_71);
        float3 param_72 = pos - float3(-1.0f, 0.1500000059604644775390625f, -2.0f);
        float param_73 = 0.3499999940395355224609375f;
        float _1987 = no_diff sdOctahedron(param_72, param_73);
        float2 param_74 = res;
        float2 param_75 = float2(_1987, 23.5599994659423828125f);
        res = opU(param_74, param_75);
        float3 param_76 = pos - float3(-1.0f, 0.1500000059604644775390625f, -1.0f);
        float2 param_77 = float2(0.300000011920928955078125f, 0.0500000007450580596923828125f);
        float _2000 = no_diff sdTriPrism(param_76, param_77);
        float2 param_78 = res;
        float2 param_79 = float2(_2000, 43.5f);
        res = opU(param_78, param_79);
        float3 param_80 = pos - float3(-1.0f, 0.25f, 0.0f);
        float3 param_81 = float3(0.20000000298023223876953125f, 0.25f, 0.0500000007450580596923828125f);
        float2 param_82 = res;
        float2 param_83 = float2(no_diff sdEllipsoid(param_80, param_81), 43.1699981689453125f);
        res = opU(param_82, param_83);
        float3 param_84 = pos - float3(-1.0f, 0.25f, 1.0f);
        float2 param_85 = float2(0.2674988210201263427734375f, 0.963558197021484375f);
        float param_86 = 0.20000000298023223876953125f;
        float param_87 = 0.300000011920928955078125f;
        float2 param_88 = float2(0.02999999932944774627685546875f, 0.07999999821186065673828125f);
        float _2033 = no_diff sdHorseshoe(param_84, param_85, param_86, param_87, param_88);
        float2 param_89 = res;
        float2 param_90 = float2(_2033, 11.5f);
        res = opU(param_89, param_90);
    }
    float3 param_91 = pos - float3(2.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_92 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (no_diff sdBox(param_91, param_92) < res.x)
    {
        float3 param_93 = pos - float3(2.0f, 0.20000000298023223876953125f, -3.0f);
        float param_94 = 0.20000000298023223876953125f;
        float param_95 = 0.0500000007450580596923828125f;
        float _2057 = no_diff sdOctogonPrism(param_93, param_94, param_95);
        float2 param_96 = res;
        float2 param_97 = float2(_2057, 51.799999237060546875f);
        res = opU(param_96, param_97);
        float3 param_98 = pos - float3(2.0f, 0.14000000059604644775390625f, -2.0f);
        float3 param_99 = float3(0.100000001490116119384765625f, -0.100000001490116119384765625f, 0.0f);
        float3 param_100 = float3(-0.20000000298023223876953125f, 0.3499999940395355224609375f, 0.100000001490116119384765625f);
        float param_101 = 0.07999999821186065673828125f;
        float2 param_102 = res;
        float2 param_103 = float2(no_diff sdCylinder(param_98, param_99, param_100, param_101), 31.200000762939453125f);
        res = opU(param_102, param_103);
        float3 param_104 = pos - float3(2.0f, 0.0900000035762786865234375f, -1.0f);
        float3 param_105 = float3(0.100000001490116119384765625f, 0.0f, 0.0f);
        float3 param_106 = float3(-0.20000000298023223876953125f, 0.4000000059604644775390625f, 0.100000001490116119384765625f);
        float param_107 = 0.1500000059604644775390625f;
        float param_108 = 0.0500000007450580596923828125f;
        float2 param_109 = res;
        float2 param_110 = float2(no_diff sdCappedCone(param_104, param_105, param_106, param_107, param_108), 46.09999847412109375f);
        res = opU(param_109, param_110);
        float3 param_111 = pos - float3(2.0f, 0.1500000059604644775390625f, 0.0f);
        float3 param_112 = float3(0.100000001490116119384765625f, 0.0f, 0.0f);
        float3 param_113 = float3(-0.100000001490116119384765625f, 0.3499999940395355224609375f, 0.100000001490116119384765625f);
        float param_114 = 0.1500000059604644775390625f;
        float param_115 = 0.0500000007450580596923828125f;
        float2 param_116 = res;
        float2 param_117 = float2(no_diff sdRoundCone(param_111, param_112, param_113, param_114, param_115), 51.700000762939453125f);
        res = opU(param_116, param_117);
        float3 param_118 = pos - float3(2.0f, 0.20000000298023223876953125f, 1.0f);
        float param_119 = 0.20000000298023223876953125f;
        float param_120 = 0.100000001490116119384765625f;
        float param_121 = 0.300000011920928955078125f;
        float2 param_122 = res;
        float2 param_123 = float2(no_diff sdRoundCone(param_118, param_119, param_120, param_121), 37.0f);
        res = opU(param_122, param_123);
    }
    return res;
}

[Differentiable]
float2 raycast(no_diff float3 ro, no_diff float3 rd, float params[4])
{
    float2 res = (-1.0f).xx;
    float tmin = 1.0f;
    float tmax = 20.0f;
    float tp1 = (0.0f - ro.y) / rd.y;
    if (tp1 > 0.0f)
    {
        tmax = min(tmax, tp1);
        res = float2(tp1, 1.0f);
    }
    float3 param = ro - float3(0.0f, 0.4000000059604644775390625f, -0.5f);
    float3 param_1 = rd;
    float3 param_2 = float3(2.5f, 0.4099999964237213134765625f, 3.0f);
    float2 tb = no_diff iBox(param, param_1, param_2);
    bool _2211 = tb.x < tb.y;
    bool _2217;
    if (_2211)
    {
        _2217 = tb.y > 0.0f;
    }
    else
    {
        _2217 = _2211;
    }
    bool _2224;
    if (_2217)
    {
        _2224 = tb.x < tmax;
    }
    else
    {
        _2224 = _2217;
    }
    if (_2224)
    {
        tmin = max(tb.x, tmin);
        tmax = min(tb.y, tmax);
        float t = tmin;

        for (int i = 0; i < 70; i++)
        {
            if (t >= tmax)
            {
                break;
            }
            float3 param_3 = ro + (rd * t);
            float2 h = map(param_3, params);
            if (abs(h.x) < (9.9999997473787516355514526367188e-05f * t))
            {
                res = float2(t, h.y);
                break;
            }
            t += h.x;
        }
    }
    return res;
}

[Differentiable]
float2 raycastMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(no_diff float3 ro, no_diff float3 rd, no_diff float params[4], Model model)
{
    float2 res = (-1.0f).xx;
    float tmin = 1.0f;
    float tmax = 20.0f;
    float tp1 = (0.0f - ro.y) / rd.y;
    if (tp1 > 0.0f)
    {
        tmax = min(tmax, tp1);
        res = float2(tp1, 1.0f);
    }
    float3 param = ro - float3(0.0f, 0.4000000059604644775390625f, -0.5f);
    float3 param_1 = rd;
    float3 param_2 = float3(2.5f, 0.4099999964237213134765625f, 3.0f);
    float2 tb = no_diff iBox(param, param_1, param_2);
    bool _2211 = tb.x < tb.y;
    bool _2217;
    if (_2211)
    {
        _2217 = tb.y > 0.0f;
    }
    else
    {
        _2217 = _2211;
    }
    bool _2224;
    if (_2217)
    {
        _2224 = tb.x < tmax;
    }
    else
    {
        _2224 = _2217;
    }
    if (_2224)
    {
        tmin = max(tb.x, tmin);
        tmax = min(tb.y, tmax);
        float t = tmin;

        for (int i = 0; i < 70; i++)
        {
            if (t >= tmax)
            {
                break;
            }
            float3 param_3 = ro + (rd * t);
            float2 h = mapMLP(param_3, params, model);
            if (abs(h.x) < (9.9999997473787516355514526367188e-05f * t))
            {
                res = float2(t, h.y);
                break;
            }
            t += h.x;
        }
    }
    return res;
}

[Differentiable]
float3 calcNormal(no_diff float3 pos, float params[4])
{
    float3 n = 0.0f.xxx;
    int _2370 = min(pc.iFrame, 0);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        float3 e = ((float3(float(((i + 3) >> 1) & 1), float((i >> 1) & 1), float(i & 1)) * 2.0f) - 1.0f.xxx) * 0.577300012111663818359375f;
        float3 param = pos + (e * 0.0005000000237487256526947021484375f);
        n += (e * map(param, params).x);
    }
    return normalize(n);
}

[Differentiable]
float3 calcNormalMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(no_diff float3 pos, no_diff float params[4], Model model)
{
    float3 n = 0.0f.xxx;
    int _2370 = min(pc.iFrame, 0);
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        float3 e = ((float3(float(((i + 3) >> 1) & 1), float((i >> 1) & 1), float(i & 1)) * 2.0f) - 1.0f.xxx) * 0.577300012111663818359375f;
        float3 param = pos + (e * 0.0005000000237487256526947021484375f);
        n += (e * mapMLP(param, params, model).x);
    }
    return normalize(n);
}

float checkersGradBox(float2 p, float2 dpdx, float2 dpdy)
{
    float2 w = (abs(dpdx) + abs(dpdy)) + 0.001000000047497451305389404296875f.xx;
    float2 i = ((abs(frac((p - (w * 0.5f)) * 0.5f) - 0.5f.xx) - abs(frac((p + (w * 0.5f)) * 0.5f) - 0.5f.xx)) * 2.0f) / w;
    return 0.5f - ((0.5f * i.x) * i.y);
}

[Differentiable]
float calcAO(no_diff float3 pos, no_diff float3 nor, float params[4])
{
    float occ = 0.0f;
    float sca = 1.0f;
    int _2421 = min(pc.iFrame, 0);
    for (int i = 0; i < 5; i++)
    {
        float h = 0.00999999977648258209228515625f + ((0.119999997317790985107421875f * float(i)) / 4.0f);
        float3 param = pos + (nor * h);
        float d = map(param, params).x;
        occ += ((h - d) * sca);
        sca *= 0.949999988079071044921875f;
        if (occ > 0.3499999940395355224609375f)
        {
            break;
        }
    }
    return clamp(1.0f - (3.0f * occ), 0.0f, 1.0f) * (0.5f + (0.5f * nor.y));
}

[Differentiable]
float calcAOMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(no_diff float3 pos, no_diff float3 nor, no_diff float params[4], Model model)
{
    float occ = 0.0f;
    float sca = 1.0f;
    int _2421 = min(pc.iFrame, 0);
    for (int i = 0; i < 5; i++)
    {
        float h = 0.00999999977648258209228515625f + ((0.119999997317790985107421875f * float(i)) / 4.0f);
        float3 param = pos + (nor * h);
        float d = mapMLP(param, params, model).x;
        occ += ((h - d) * sca);
        sca *= 0.949999988079071044921875f;
        if (occ > 0.3499999940395355224609375f)
        {
            break;
        }
    }
    return clamp(1.0f - (3.0f * occ), 0.0f, 1.0f) * (0.5f + (0.5f * nor.y));
}

[Differentiable]
float calcSoftshadow(no_diff float3 ro, no_diff float3 rd, no_diff float mint, no_diff inout float tmax, float params[4])
{
    float tp = (0.800000011920928955078125f - ro.y) / rd.y;
    if (tp > 0.0f)
    {
        tmax = min(tmax, tp);
    }
    float res = 1.0f;
    float t = mint;
    int _2310 = min(pc.iFrame, 0);
    for (int i = 0; i < 24; i++)
    {
        float3 param = ro + (rd * t);
        float h = map(param, params).x;
        float s = clamp((8.0f * h) / t, 0.0f, 1.0f);
        res = min(res, s);
        t += clamp(h, 0.00999999977648258209228515625f, 0.20000000298023223876953125f);
        if ((res < 0.0040000001899898052215576171875f) || (t > tmax))
        {
            break;
        }
    }
    res = clamp(res, 0.0f, 1.0f);
    return (res * res) * (3.0f - (2.0f * res));
}

[Differentiable]
float calcSoftshadowMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(no_diff float3 ro, no_diff float3 rd, no_diff float mint, no_diff inout float tmax, no_diff float params[4], Model model)
{
    float tp = (0.800000011920928955078125f - ro.y) / rd.y;
    if (tp > 0.0f)
    {
        tmax = min(tmax, tp);
    }
    float res = 1.0f;
    float t = mint;
    int _2310 = min(pc.iFrame, 0);
    for (int i = 0; i < 24; i++)
    {
        float3 param = ro + (rd * t);
        float h = mapMLP(param, params, model).x;
        float s = clamp((8.0f * h) / t, 0.0f, 1.0f);
        res = min(res, s);
        t += clamp(h, 0.00999999977648258209228515625f, 0.20000000298023223876953125f);
        if ((res < 0.0040000001899898052215576171875f) || (t > tmax))
        {
            break;
        }
    }
    res = clamp(res, 0.0f, 1.0f);
    return (res * res) * (3.0f - (2.0f * res));
}

[Differentiable]
float3 render(no_diff float3 ro, no_diff float3 rd, no_diff float3 rdx, no_diff float3 rdy, float params[4])
{
    float3 col = float3(0.699999988079071044921875f, 0.699999988079071044921875f, 0.89999997615814208984375f) - (max(rd.y, 0.0f) * 0.300000011920928955078125f).xxx;
    float3 param = ro;
    float3 param_1 = rd;
    float2 res = raycast(param, param_1, params);
    float t = res.x;
    float m = res.y;
    if (m > (-0.5f))
    {
        float3 pos = ro + (rd * t);
        float3 _2552;
        if (m < 1.5f)
        {
            _2552 = float3(0.0f, 1.0f, 0.0f);
        }
        else
        {
            float3 param_2 = pos;
            _2552 = calcNormal(param_2, params);
        }
        float3 nor = _2552;
        float3 ref = reflect(rd, nor);
        col = 0.20000000298023223876953125f.xxx + (sin((m * 2.0f).xxx + float3(0.0f, 1.0f, 2.0f)) * 0.20000000298023223876953125f);
        float ks = 1.0f;
        if (m < 1.5f)
        {
            float3 dpdx = ((rd / rd.y.xxx) - (rdx / rdx.y.xxx)) * ro.y;
            float3 dpdy = ((rd / rd.y.xxx) - (rdy / rdy.y.xxx)) * ro.y;
            float2 param_3 = pos.xz * 3.0f;
            float2 param_4 = dpdx.xz * 3.0f;
            float2 param_5 = dpdy.xz * 3.0f;
            float f = no_diff checkersGradBox(param_3, param_4, param_5);
            col = 0.1500000059604644775390625f.xxx + (0.0500000007450580596923828125f.xxx * f);
            ks = 0.4000000059604644775390625f;
        }
        float3 param_6 = pos;
        float3 param_7 = nor;
        float occ = calcAO(param_6, param_7, params);
        float3 lin = 0.0f.xxx;
        float3 lig = float3(-0.56980288028717041015625f, 0.455842316150665283203125f, -0.683763444423675537109375f);
        float3 hal = normalize(lig - rd);
        float dif = clamp(dot(nor, lig), 0.0f, 1.0f);
        float3 param_8 = pos;
        float3 param_9 = lig;
        float param_10 = 0.0199999995529651641845703125f;
        float param_11 = 2.5f;
        float _2657 = calcSoftshadow(param_8, param_9, param_10, param_11, params);
        dif *= _2657;
        float spe = pow(clamp(dot(nor, hal), 0.0f, 1.0f), 16.0f);
        spe *= dif;
        spe *= (0.039999999105930328369140625f + (0.959999978542327880859375f * pow(clamp(1.0f - dot(hal, lig), 0.0f, 1.0f), 5.0f)));
        lin += (((col * 2.2000000476837158203125f) * dif) * float3(1.2999999523162841796875f, 1.0f, 0.699999988079071044921875f));
        lin += ((float3(1.2999999523162841796875f, 1.0f, 0.699999988079071044921875f) * (5.0f * spe)) * ks);
        float dif_1 = sqrt(clamp(0.5f + (0.5f * nor.y), 0.0f, 1.0f));
        dif_1 *= occ;
        float spe_1 = smoothstep(-0.20000000298023223876953125f, 0.20000000298023223876953125f, ref.y);
        spe_1 *= dif_1;
        spe_1 *= (0.039999999105930328369140625f + (0.959999978542327880859375f * pow(clamp(1.0f + dot(nor, rd), 0.0f, 1.0f), 5.0f)));
        float3 param_12 = pos;
        float3 param_13 = ref;
        float param_14 = 0.0199999995529651641845703125f;
        float param_15 = 2.5f;
        float _2732 = calcSoftshadow(param_12, param_13, param_14, param_15, params);
        spe_1 *= _2732;
        lin += (((col * 0.60000002384185791015625f) * dif_1) * float3(0.4000000059604644775390625f, 0.60000002384185791015625f, 1.14999997615814208984375f));
        lin += ((float3(0.4000000059604644775390625f, 0.60000002384185791015625f, 1.2999999523162841796875f) * (2.0f * spe_1)) * ks);
        float dif_2 = clamp(dot(nor, float3(0.6401844024658203125f, 0.0f, 0.76822125911712646484375f)), 0.0f, 1.0f) * clamp(1.0f - pos.y, 0.0f, 1.0f);
        dif_2 *= occ;
        lin += (((col * 0.550000011920928955078125f) * dif_2) * 0.25f.xxx);
        float dif_3 = pow(clamp(1.0f + dot(nor, rd), 0.0f, 1.0f), 2.0f);
        dif_3 *= occ;
        lin += (((col * 0.25f) * dif_3) * 1.0f.xxx);
        col = lin;
        col = lerp(col, float3(0.699999988079071044921875f, 0.699999988079071044921875f, 0.89999997615814208984375f), (1.0f - exp((((-9.9999997473787516355514526367188e-05f) * t) * t) * t)).xxx);
    }
    return float3(clamp(col, 0.0f.xxx, 1.0f.xxx));
}

[Differentiable]
float3 renderMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(no_diff float3 ro, no_diff float3 rd, no_diff float3 rdx, no_diff float3 rdy, no_diff float params[4], Model model)
{
    float3 col = float3(0.699999988079071044921875f, 0.699999988079071044921875f, 0.89999997615814208984375f) - (max(rd.y, 0.0f) * 0.300000011920928955078125f).xxx;
    float3 param = ro;
    float3 param_1 = rd;
    float2 res = raycastMLP(param, param_1, params, model);
    float t = res.x;
    float m = res.y;
    if (m > (-0.5f))
    {
        float3 pos = ro + (rd * t);
        float3 _2552;
        if (m < 1.5f)
        {
            _2552 = float3(0.0f, 1.0f, 0.0f);
        }
        else
        {
            float3 param_2 = pos;
            _2552 = calcNormalMLP(param_2, params, model);
        }
        float3 nor = _2552;
        float3 ref = reflect(rd, nor);
        col = 0.20000000298023223876953125f.xxx + (sin((m * 2.0f).xxx + float3(0.0f, 1.0f, 2.0f)) * 0.20000000298023223876953125f);
        float ks = 1.0f;
        if (m < 1.5f)
        {
            float3 dpdx = ((rd / rd.y.xxx) - (rdx / rdx.y.xxx)) * ro.y;
            float3 dpdy = ((rd / rd.y.xxx) - (rdy / rdy.y.xxx)) * ro.y;
            float2 param_3 = pos.xz * 3.0f;
            float2 param_4 = dpdx.xz * 3.0f;
            float2 param_5 = dpdy.xz * 3.0f;
            float f = no_diff checkersGradBox(param_3, param_4, param_5);
            col = 0.1500000059604644775390625f.xxx + (0.0500000007450580596923828125f.xxx * f);
            ks = 0.4000000059604644775390625f;
        }
        float3 param_6 = pos;
        float3 param_7 = nor;
        float occ = calcAOMLP(param_6, param_7, params, model);
        float3 lin = 0.0f.xxx;
        float3 lig = float3(-0.56980288028717041015625f, 0.455842316150665283203125f, -0.683763444423675537109375f);
        float3 hal = normalize(lig - rd);
        float dif = clamp(dot(nor, lig), 0.0f, 1.0f);
        float3 param_8 = pos;
        float3 param_9 = lig;
        float param_10 = 0.0199999995529651641845703125f;
        float param_11 = 2.5f;
        float _2657 = calcSoftshadowMLP(param_8, param_9, param_10, param_11, params, model);
        dif *= _2657;
        float spe = pow(clamp(dot(nor, hal), 0.0f, 1.0f), 16.0f);
        spe *= dif;
        spe *= (0.039999999105930328369140625f + (0.959999978542327880859375f * pow(clamp(1.0f - dot(hal, lig), 0.0f, 1.0f), 5.0f)));
        lin += (((col * 2.2000000476837158203125f) * dif) * float3(1.2999999523162841796875f, 1.0f, 0.699999988079071044921875f));
        lin += ((float3(1.2999999523162841796875f, 1.0f, 0.699999988079071044921875f) * (5.0f * spe)) * ks);
        float dif_1 = sqrt(clamp(0.5f + (0.5f * nor.y), 0.0f, 1.0f));
        dif_1 *= occ;
        float spe_1 = smoothstep(-0.20000000298023223876953125f, 0.20000000298023223876953125f, ref.y);
        spe_1 *= dif_1;
        spe_1 *= (0.039999999105930328369140625f + (0.959999978542327880859375f * pow(clamp(1.0f + dot(nor, rd), 0.0f, 1.0f), 5.0f)));
        float3 param_12 = pos;
        float3 param_13 = ref;
        float param_14 = 0.0199999995529651641845703125f;
        float param_15 = 2.5f;
        float _2732 = calcSoftshadowMLP(param_12, param_13, param_14, param_15, params, model);
        spe_1 *= _2732;
        lin += (((col * 0.60000002384185791015625f) * dif_1) * float3(0.4000000059604644775390625f, 0.60000002384185791015625f, 1.14999997615814208984375f));
        lin += ((float3(0.4000000059604644775390625f, 0.60000002384185791015625f, 1.2999999523162841796875f) * (2.0f * spe_1)) * ks);
        float dif_2 = clamp(dot(nor, float3(0.6401844024658203125f, 0.0f, 0.76822125911712646484375f)), 0.0f, 1.0f) * clamp(1.0f - pos.y, 0.0f, 1.0f);
        dif_2 *= occ;
        lin += (((col * 0.550000011920928955078125f) * dif_2) * 0.25f.xxx);
        float dif_3 = pow(clamp(1.0f + dot(nor, rd), 0.0f, 1.0f), 2.0f);
        dif_3 *= occ;
        lin += (((col * 0.25f) * dif_3) * 1.0f.xxx);
        col = lin;
        col = lerp(col, float3(0.699999988079071044921875f, 0.699999988079071044921875f, 0.89999997615814208984375f), (1.0f - exp((((-9.9999997473787516355514526367188e-05f) * t) * t) * t)).xxx);
    }
    return float3(clamp(col, 0.0f.xxx, 1.0f.xxx));
}

[Differentiable]
void mainImage(inout float4 fragColor, no_diff float2 fragCoord, float params[4])
{
    float2 mo = pc.iMouse.xy / pc.iResolution.xy;
    float time = 32.0f + (pc.iTime * 1.5f);
    float3 ta = float3(0.25f, -0.75f, -0.75f);
    float3 ro = ta + float3(4.5f * cos((0.100000001490116119384765625f * time) + (7.0f * mo.x)), 2.2000000476837158203125f, 4.5f * sin((0.100000001490116119384765625f * time) + (7.0f * mo.x)));
    float3 param = ro;
    float3 param_1 = ta;
    float param_2 = 0.0f;
    float3x3 ca = no_diff setCamera(param, param_1, param_2);
    float3 tot = 0.0f.xxx;
    int _2910 = min(pc.iFrame, 0);
    [ForceUnroll]
    for (int m = 0; m < 1; m++)
    {
        int _2921 = min(pc.iFrame, 0);
        [ForceUnroll]
        for (int n = 0; n < 1; n++)
        {
            float2 o = (float2(float(m), float(n)) / 2.0f.xx) - 0.5f.xx;
            float2 p = (((fragCoord + o) * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
            float3 rd = mul(normalize(float3(p, 2.5f)), ca);
            float2 px = (((fragCoord + float2(1.0f, 0.0f)) * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
            float2 py = (((fragCoord + float2(0.0f, 1.0f)) * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
            float3 rdx = mul(normalize(float3(px, 2.5f)), ca);
            float3 rdy = mul(normalize(float3(py, 2.5f)), ca);
            float3 param_3 = ro;
            float3 param_4 = rd;
            float3 param_5 = rdx;
            float3 param_6 = rdy;
            float3 col = render(param_3, param_4, param_5, param_6, params);
            col = pow(col, 0.4544999897480010986328125f.xxx);
            tot += col;
        }
    }
    //tot /= 4.0f.xxx;
    fragColor = float4(tot, 1.0f);
}

// MLP mainImage – replaces sdSphere with model.forward(normal).
// Model must implement rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>.
[Differentiable]
void mainImageMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(
    inout float4 fragColor,
    no_diff float2 fragCoord,
    no_diff float params[4],
    Model model)
{
    float2 mo = pc.iMouse.xy / pc.iResolution.xy;
    float time = 32.0f + (pc.iTime * 1.5f);
    float3 ta = float3(0.25f, -0.75f, -0.75f);
    float3 ro = ta + float3(4.5f * cos((0.100000001490116119384765625f * time) + (7.0f * mo.x)), 2.2000000476837158203125f, 4.5f * sin((0.100000001490116119384765625f * time) + (7.0f * mo.x)));
    float3 param = ro;
    float3 param_1 = ta;
    float param_2 = 0.0f;
    float3x3 ca = no_diff setCamera(param, param_1, param_2);
    float3 tot = 0.0f.xxx;
    int _2910 = min(pc.iFrame, 0);
    [ForceUnroll]
    for (int m = 0; m < 1; m++)
    {
        int _2921 = min(pc.iFrame, 0);
        [ForceUnroll]
        for (int n = 0; n < 1; n++)
        {
            float2 o = (float2(float(m), float(n)) / 2.0f.xx) - 0.5f.xx;
            float2 p = (((fragCoord + o) * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
            float3 rd = mul(normalize(float3(p, 2.5f)), ca);
            float2 px = (((fragCoord + float2(1.0f, 0.0f)) * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
            float2 py = (((fragCoord + float2(0.0f, 1.0f)) * 2.0f) - pc.iResolution.xy) / pc.iResolution.y.xx;
            float3 rdx = mul(normalize(float3(px, 2.5f)), ca);
            float3 rdy = mul(normalize(float3(py, 2.5f)), ca);
            float3 param_3 = ro;
            float3 param_4 = rd;
            float3 param_5 = rdx;
            float3 param_6 = rdy;
            float3 col = renderMLP(param_3, param_4, param_5, param_6, params, model);
            col = pow(col, 0.4544999897480010986328125f.xxx);
            tot += col;
        }
    }
    //tot /= 4.0f.xxx;
    fragColor = float4(tot, 1.0f);
}

// ╔══════════════════════════════════════════════════════════════════════════╗
// ║  SHADERTOY END                                                           ║
// ╚══════════════════════════════════════════════════════════════════════════╝

// ── Slangpy entry points ──────────────────────────────────────────────────────

// Reference render using analytic params (no gradient tracking required).
float4 renderImage(no_diff float2 uv,
                   no_diff float3 resolution, no_diff float time,
                   no_diff int frame, no_diff float4 mouse,
                   float params[4])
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
    no_diff float params[4],
    Model model)
{
    pc.iResolution = resolution; pc.iTime = time;
    pc.iFrame = frame; pc.iMouse = mouse;
    float4 fragColor;
    mainImageMLP(fragColor, uv * pc.iResolution.xy, params, model);
    return float4(fragColor.xyz, 1.0f);
}

// Per-pixel squared-error loss between MLP render and reference colour.
// Differentiable w.r.t. model weights only; lossScale = grad_scale / num_pixels.
[Differentiable]
float perPixelLossMLP<Model : rtxns::IModule<half, MLP_FAN_IN, MLP_FAN_OUT>>(
    no_diff float2 uv,
    no_diff float3 resolution, no_diff float time,
    no_diff int frame, no_diff float4 mouse,
    no_diff float params[4],
    Model model,
    no_diff float3 refColor)
{
    float4 rendered = renderImageMLP(uv, resolution, time, frame, mouse, params, model);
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
    float  params[4],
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

    bwd_diff(perPixelLossMLP)(uv, resolution, time, frame, mouse, params, model, refColor, lossScale);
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
