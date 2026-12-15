// Based on "Raymarching - Primitives" by Inigo Quilez
// https://www.shadertoy.com/view/Xds3zN
// Converted from GLSL to Slang and modified for this project. The original
// code is licensed under the MIT License reproduced below.
//
// The MIT License
// Copyright © 2013 Inigo Quilez
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import slangpy;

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

// AUTODIFF CHANGE 1: [Differentiable] on sdSphere — it is the only SDF that
// depends on the optimisable parameters (sphereCenter, sphereRadius).
[Differentiable]
float sdSphere(float3 p, float s)
{
    return length(p) - s;
}

// AUTODIFF CHANGE 2: [Differentiable] on opU — routes the gradient through
// whichever SDF wins the min-comparison.  The bool branch selector has zero
// derivative and Slang treats it as a primal choice, so the gradient flows
// only through the winning branch (correct behaviour for a differentiable min).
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

float2 map(float3 pos)
{
    float2 res = float2(pos.y, 0.0f);
    float3 param = pos - float3(-2.0f, 0.300000011920928955078125f, 0.25f);
    float3 param_1 = float3(0.300000011920928955078125f, 0.300000011920928955078125f, 1.0f);
    if (sdBox(param, param_1) < res.x)
    {
        float3 param_2 = pos - float3(-2.0f, 0.25f, 0.0f);
        float param_3 = 0.25f;
        float2 param_4 = res;
        float2 param_5 = float2(sdSphere(param_2, param_3), 26.8999996185302734375f);
        res = opU(param_4, param_5);
        float3 param_6 = (pos - float3(-2.0f, 0.25f, 1.0f)).xzy;
        float param_7 = 0.1500000059604644775390625f;
        float param_8 = 0.25f;
        float param_9 = 0.039999999105930328369140625f;
        float param_10 = 0.07999999821186065673828125f;
        float _1773 = sdRhombus(param_6, param_7, param_8, param_9, param_10);
        float2 param_11 = res;
        float2 param_12 = float2(_1773, 17.0f);
        res = opU(param_11, param_12);
    }
    float3 param_13 = pos - float3(0.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_14 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (sdBox(param_13, param_14) < res.x)
    {
        float3 param_15 = (pos - float3(0.0f, 0.300000011920928955078125f, 1.0f)) * float3(1.0f, -1.0f, 1.0f);
        float2 param_16 = float2(0.86602497100830078125f, -0.5f);
        float param_17 = 0.25f;
        float param_18 = 0.0500000007450580596923828125f;
        float _1807 = sdCappedTorus(param_15, param_16, param_17, param_18);
        float2 param_19 = res;
        float2 param_20 = float2(_1807, 25.0f);
        res = opU(param_19, param_20);
        float3 param_21 = pos - float3(0.0f, 0.25f, 0.0f);
        float3 param_22 = float3(0.300000011920928955078125f, 0.25f, 0.20000000298023223876953125f);
        float param_23 = 0.02500000037252902984619140625f;
        float _1823 = sdBoxFrame(param_21, param_22, param_23);
        float2 param_24 = res;
        float2 param_25 = float2(_1823, 16.8999996185302734375f);
        res = opU(param_24, param_25);
        float3 param_26 = pos - float3(0.0f, 0.449999988079071044921875f, -1.0f);
        float2 param_27 = float2(0.60000002384185791015625f, 0.800000011920928955078125f);
        float param_28 = 0.449999988079071044921875f;
        float2 param_29 = res;
        float2 param_30 = float2(sdCone(param_26, param_27, param_28), 55.0f);
        res = opU(param_29, param_30);
        float3 param_31 = pos - float3(0.0f, 0.25f, -2.0f);
        float param_32 = 0.25f;
        float param_33 = 0.25f;
        float param_34 = 0.100000001490116119384765625f;
        float2 param_35 = res;
        float2 param_36 = float2(sdCappedCone(param_31, param_32, param_33, param_34), 13.6700000762939453125f);
        res = opU(param_35, param_36);
        float3 param_37 = pos - float3(0.0f, 0.0f, -3.0f);
        float2 param_38 = float2(0.60000002384185791015625f, 0.800000011920928955078125f);
        float param_39 = 0.4000000059604644775390625f;
        float2 param_40 = res;
        float2 param_41 = float2(sdSolidAngle(param_37, param_38, param_39), 49.130001068115234375f);
        res = opU(param_40, param_41);
    }
    float3 param_42 = pos - float3(1.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_43 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (sdBox(param_42, param_43) < res.x)
    {
        float3 param_44 = (pos - float3(1.0f, 0.300000011920928955078125f, 1.0f)).xzy;
        float2 param_45 = float2(0.25f, 0.0500000007450580596923828125f);
        float2 param_46 = res;
        float2 param_47 = float2(sdTorus(param_44, param_45), 7.099999904632568359375f);
        res = opU(param_46, param_47);
        float3 param_48 = pos - float3(1.0f, 0.25f, 0.0f);
        float3 param_49 = float3(0.300000011920928955078125f, 0.25f, 0.100000001490116119384765625f);
        float2 param_50 = res;
        float2 param_51 = float2(sdBox(param_48, param_49), 3.0f);
        res = opU(param_50, param_51);
        float3 param_52 = pos - float3(1.0f, 0.0f, -1.0f);
        float3 param_53 = float3(-0.100000001490116119384765625f, 0.100000001490116119384765625f, -0.100000001490116119384765625f);
        float3 param_54 = float3(0.20000000298023223876953125f, 0.4000000059604644775390625f, 0.20000000298023223876953125f);
        float param_55 = 0.100000001490116119384765625f;
        float2 param_56 = res;
        float2 param_57 = float2(sdCapsule(param_52, param_53, param_54, param_55), 31.8999996185302734375f);
        res = opU(param_56, param_57);
        float3 param_58 = pos - float3(1.0f, 0.25f, -2.0f);
        float2 param_59 = float2(0.1500000059604644775390625f, 0.25f);
        float2 param_60 = res;
        float2 param_61 = float2(sdCylinder(param_58, param_59), 8.0f);
        res = opU(param_60, param_61);
        float3 param_62 = pos - float3(1.0f, 0.20000000298023223876953125f, -3.0f);
        float2 param_63 = float2(0.20000000298023223876953125f, 0.0500000007450580596923828125f);
        float _1950 = sdHexPrism(param_62, param_63);
        float2 param_64 = res;
        float2 param_65 = float2(_1950, 18.3999996185302734375f);
        res = opU(param_64, param_65);
    }
    float3 param_66 = pos - float3(-1.0f, 0.3499999940395355224609375f, -1.0f);
    float3 param_67 = float3(0.3499999940395355224609375f, 0.3499999940395355224609375f, 2.5f);
    if (sdBox(param_66, param_67) < res.x)
    {
        float3 param_68 = pos - float3(-1.0f, -0.60000002384185791015625f, -3.0f);
        float param_69 = 1.0f;
        float _1975 = sdPyramid(param_68, param_69);
        float2 param_70 = res;
        float2 param_71 = float2(_1975, 13.56000041961669921875f);
        res = opU(param_70, param_71);
        float3 param_72 = pos - float3(-1.0f, 0.1500000059604644775390625f, -2.0f);
        float param_73 = 0.3499999940395355224609375f;
        float _1987 = sdOctahedron(param_72, param_73);
        float2 param_74 = res;
        float2 param_75 = float2(_1987, 23.5599994659423828125f);
        res = opU(param_74, param_75);
        float3 param_76 = pos - float3(-1.0f, 0.1500000059604644775390625f, -1.0f);
        float2 param_77 = float2(0.300000011920928955078125f, 0.0500000007450580596923828125f);
        float _2000 = sdTriPrism(param_76, param_77);
        float2 param_78 = res;
        float2 param_79 = float2(_2000, 43.5f);
        res = opU(param_78, param_79);
        float3 param_80 = pos - float3(-1.0f, 0.25f, 0.0f);
        float3 param_81 = float3(0.20000000298023223876953125f, 0.25f, 0.0500000007450580596923828125f);
        float2 param_82 = res;
        float2 param_83 = float2(sdEllipsoid(param_80, param_81), 43.1699981689453125f);
        res = opU(param_82, param_83);
        float3 param_84 = pos - float3(-1.0f, 0.25f, 1.0f);
        float2 param_85 = float2(0.2674988210201263427734375f, 0.963558197021484375f);
        float param_86 = 0.20000000298023223876953125f;
        float param_87 = 0.300000011920928955078125f;
        float2 param_88 = float2(0.02999999932944774627685546875f, 0.07999999821186065673828125f);
        float _2033 = sdHorseshoe(param_84, param_85, param_86, param_87, param_88);
        float2 param_89 = res;
        float2 param_90 = float2(_2033, 11.5f);
        res = opU(param_89, param_90);
    }
    float3 param_91 = pos - float3(2.0f, 0.300000011920928955078125f, -1.0f);
    float3 param_92 = float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f);
    if (sdBox(param_91, param_92) < res.x)
    {
        float3 param_93 = pos - float3(2.0f, 0.20000000298023223876953125f, -3.0f);
        float param_94 = 0.20000000298023223876953125f;
        float param_95 = 0.0500000007450580596923828125f;
        float _2057 = sdOctogonPrism(param_93, param_94, param_95);
        float2 param_96 = res;
        float2 param_97 = float2(_2057, 51.799999237060546875f);
        res = opU(param_96, param_97);
        float3 param_98 = pos - float3(2.0f, 0.14000000059604644775390625f, -2.0f);
        float3 param_99 = float3(0.100000001490116119384765625f, -0.100000001490116119384765625f, 0.0f);
        float3 param_100 = float3(-0.20000000298023223876953125f, 0.3499999940395355224609375f, 0.100000001490116119384765625f);
        float param_101 = 0.07999999821186065673828125f;
        float2 param_102 = res;
        float2 param_103 = float2(sdCylinder(param_98, param_99, param_100, param_101), 31.200000762939453125f);
        res = opU(param_102, param_103);
        float3 param_104 = pos - float3(2.0f, 0.0900000035762786865234375f, -1.0f);
        float3 param_105 = float3(0.100000001490116119384765625f, 0.0f, 0.0f);
        float3 param_106 = float3(-0.20000000298023223876953125f, 0.4000000059604644775390625f, 0.100000001490116119384765625f);
        float param_107 = 0.1500000059604644775390625f;
        float param_108 = 0.0500000007450580596923828125f;
        float2 param_109 = res;
        float2 param_110 = float2(sdCappedCone(param_104, param_105, param_106, param_107, param_108), 46.09999847412109375f);
        res = opU(param_109, param_110);
        float3 param_111 = pos - float3(2.0f, 0.1500000059604644775390625f, 0.0f);
        float3 param_112 = float3(0.100000001490116119384765625f, 0.0f, 0.0f);
        float3 param_113 = float3(-0.100000001490116119384765625f, 0.3499999940395355224609375f, 0.100000001490116119384765625f);
        float param_114 = 0.1500000059604644775390625f;
        float param_115 = 0.0500000007450580596923828125f;
        float2 param_116 = res;
        float2 param_117 = float2(sdRoundCone(param_111, param_112, param_113, param_114, param_115), 51.700000762939453125f);
        res = opU(param_116, param_117);
        float3 param_118 = pos - float3(2.0f, 0.20000000298023223876953125f, 1.0f);
        float param_119 = 0.20000000298023223876953125f;
        float param_120 = 0.100000001490116119384765625f;
        float param_121 = 0.300000011920928955078125f;
        float2 param_122 = res;
        float2 param_123 = float2(sdRoundCone(param_118, param_119, param_120, param_121), 37.0f);
        res = opU(param_122, param_123);
    }
    return res;
}

float2 raycast(float3 ro, float3 rd)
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
    float2 tb = iBox(param, param_1, param_2);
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
        for (int i = 0; (i < 70) && (t < tmax); i++)
        {
            float3 param_3 = ro + (rd * t);
            float2 h = map(param_3);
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

float3 calcNormal(float3 pos)
{
    float3 n = 0.0f.xxx;
    for (int i = 0; i < 4; i++)
    {
        float3 e = ((float3(float(((i + 3) >> 1) & 1), float((i >> 1) & 1), float(i & 1)) * 2.0f) - 1.0f.xxx) * 0.577300012111663818359375f;
        float3 param = pos + (e * 0.0005000000237487256526947021484375f);
        n += (e * map(param).x);
    }
    return normalize(n);
}

float checkersGradBox(float2 p, float2 dpdx, float2 dpdy)
{
    float2 w = (abs(dpdx) + abs(dpdy)) + 0.001000000047497451305389404296875f.xx;
    float2 i = ((abs(frac((p - (w * 0.5f)) * 0.5f) - 0.5f.xx) - abs(frac((p + (w * 0.5f)) * 0.5f) - 0.5f.xx)) * 2.0f) / w;
    return 0.5f - ((0.5f * i.x) * i.y);
}

float calcAO(float3 pos, float3 nor)
{
    return 1.0f;
    float occ = 0.0f;
    float sca = 1.0f;
    for (int i = 0; i < 5; i++)
    {
        float h = 0.00999999977648258209228515625f + ((0.119999997317790985107421875f * float(i)) / 4.0f);
        float3 param = pos + (nor * h);
        float d = map(param).x;
        occ += ((h - d) * sca);
        sca *= 0.949999988079071044921875f;
        if (occ > 0.3499999940395355224609375f)
        {
            break;
        }
    }
    return clamp(1.0f - (3.0f * occ), 0.0f, 1.0f) * (0.5f + (0.5f * nor.y));
}

float calcSoftshadow(float3 ro, float3 rd, float mint, inout float tmax)
{
    return 0.0f;
    float tp = (0.800000011920928955078125f - ro.y) / rd.y;
    if (tp > 0.0f)
    {
        tmax = min(tmax, tp);
    }
    float res = 1.0f;
    float t = mint;
    for (int i = 0; i < 24; i++)
    {
        float3 param = ro + (rd * t);
        float h = map(param).x;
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

// AUTODIFF CHANGE 8: calcAODiff — AO computed via mapDiff so the ambient
// occlusion queries are consistent with the current optimisable sphere params.
// Early-out break removed to avoid data-dependent control flow in autodiff.
[Differentiable]
float calcAODiff(float3 pos, float3 nor, float3 sphereCenter, float sphereRadius)
{
//    return 1.0f;
    float occ = 0.0f;
    float sca = 1.0f;
    for (int i = 0; i < 5; i++)
    {
        float h = 0.00999999977648258209228515625f + ((0.119999997317790985107421875f * float(i)) / 4.0f);
        float d = mapDiff(pos + nor * h, sphereCenter, sphereRadius).x;
        occ += (h - d) * sca;
        sca *= 0.949999988079071044921875f;
    }
    return clamp(1.0f - (3.0f * occ), 0.0f, 1.0f) * (0.5f + (0.5f * nor.y));
}

// AUTODIFF CHANGE 9: calcSoftshadowDiff — soft-shadow computed via mapDiff so
// shadow queries are consistent with the current optimisable sphere params.
// tmax passed by value (not inout) so Slang autodiff can handle the function.
// Early-out break on res removed to avoid data-dependent control flow issues.
[Differentiable]
float calcSoftshadowDiff(float3 ro, float3 rd,
                         no_diff float mint, no_diff float tmax_in,
                         float3 sphereCenter, float sphereRadius)
{
//    return 0.0f;
    float res = 1.0f;
    float t = mint;
    for (int i = 0; i < 24; i++)
    {
        float h = mapDiff(ro + t * rd, sphereCenter, sphereRadius).x;
        float s = clamp((8.0f * h) / t, 0.0f, 1.0f);
        res = min(res, s);
        t += clamp(h, 0.00999999977648258209228515625f, 0.20000000298023223876953125f);
        if (t > tmax_in) break;
    }
    res = clamp(res, 0.0f, 1.0f);
    return (res * res) * (3.0f - (2.0f * res));
}

float3 render(float3 ro, float3 rd, float3 rdx, float3 rdy)
{
    float3 col = float3(0.699999988079071044921875f, 0.699999988079071044921875f, 0.89999997615814208984375f) - (max(rd.y, 0.0f) * 0.300000011920928955078125f).xxx;
    float3 param = ro;
    float3 param_1 = rd;
    float2 res = raycast(param, param_1);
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
            _2552 = calcNormal(param_2);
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
            float f = checkersGradBox(param_3, param_4, param_5);
            col = 0.1500000059604644775390625f.xxx + (0.0500000007450580596923828125f.xxx * f);
            ks = 0.4000000059604644775390625f;
        }
        float3 param_6 = pos;
        float3 param_7 = nor;
        float occ = calcAO(param_6, param_7);
        float3 lin = 0.0f.xxx;
        float3 lig = float3(-0.56980288028717041015625f, 0.455842316150665283203125f, -0.683763444423675537109375f);
        float3 hal = normalize(lig - rd);
        float dif = clamp(dot(nor, lig), 0.0f, 1.0f);
        float3 param_8 = pos;
        float3 param_9 = lig;
        float param_10 = 0.0199999995529651641845703125f;
        float param_11 = 2.5f;
        float _2657 = calcSoftshadow(param_8, param_9, param_10, param_11);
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
        float _2732 = calcSoftshadow(param_12, param_13, param_14, param_15);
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
    return clamp(col, 0.0f.xxx, 1.0f.xxx);
}

void mainImage(inout float4 fragColor, float2 fragCoord, float2 resolution)
{
    float2 mo  = float2(0.0f, 0.0f);   // no mouse in compute mode
    float time = 32.0f;                 // fixed frame for reproducible reference
    float3 ta = float3(0.25f, -0.75f, -0.75f);
    float3 ro = ta + float3(4.5f * cos((0.100000001490116119384765625f * time) + (7.0f * mo.x)), 2.2000000476837158203125f, 4.5f * sin((0.100000001490116119384765625f * time) + (7.0f * mo.x)));
    float3 param = ro;
    float3 param_1 = ta;
    float param_2 = 0.0f;
    float3x3 ca = setCamera(param, param_1, param_2);
    float3 tot = 0.0f.xxx;
    for (int m = 0; m < 2; m++)
    {
        for (int n = 0; n < 2; n++)
        {
            float2 o = (float2(float(m), float(n)) / 2.0f.xx) - 0.5f.xx;
            float2 p = (((fragCoord + o) * 2.0f) - resolution) / resolution.y.xx;
            float3 rd = mul(normalize(float3(p, 2.5f)), ca);
            float2 px = (((fragCoord + float2(1.0f, 0.0f)) * 2.0f) - resolution) / resolution.y.xx;
            float2 py = (((fragCoord + float2(0.0f, 1.0f)) * 2.0f) - resolution) / resolution.y.xx;
            float3 rdx = mul(normalize(float3(px, 2.5f)), ca);
            float3 rdy = mul(normalize(float3(py, 2.5f)), ca);
            float3 param_3 = ro;
            float3 param_4 = rd;
            float3 param_5 = rdx;
            float3 param_6 = rdy;
            float3 col = render(param_3, param_4, param_5, param_6);
            col = pow(col, 0.4544999897480010986328125f.xxx);
            tot += col;
        }
    }
    tot /= 4.0f.xxx;
    fragColor = float4(tot, 1.0f);
}

// ── Public API ────────────────────────────────────────────────────────────────

// Primal render — maps UV in [0,1]² to a pixel colour.
// resolution is the image size in pixels (e.g. float2(512, 512)).
float4 renderPixel(float2 uv, float2 resolution)
{
    float4 fragColor;
    mainImage(fragColor, uv * resolution, resolution);
    return fragColor;
}

// ── Autodiff section ──────────────────────────────────────────────────────────
//
// Goal: recover the sphere's center (float3) and radius (float) by minimising
// per-pixel MSE between a reference render and a render with optimisable params.
//
// Implementation strategy (minimal changes):
//   • sdSphere + opU are already marked [Differentiable] (CHANGES 1 & 2 above).
//   • mapDiff  — differentiable copy of map(), with the sphere SDF threaded
//                through.  All other SDF calls wrapped with no_diff because
//                they have no dependency on the optimisable parameters.
//   • calcNormalDiff — finite-diff tetrahedron stencil using mapDiff.
//                NOTE: ∂normal/∂sphereRadius ≈ 0 here (tetrahedral stencil
//                sums to zero, same as documented in sphere_gradient.slang).
//                ∂normal/∂sphereCenter is non-zero.
//   • raycastDiff — sphere-march using mapDiff; accumulates ∂t/∂params.
//   • renderColorDiff — differentiable shading; calcAO and calcSoftshadow are
//                called with no_diff (secondary effects, too complex to thread).
//   • msePixel / perPixelGradients — loss + bwd_diff entry point.

// AUTODIFF CHANGE 3: mapDiff — differentiable version of map().
// Sphere SDF uses the optimisable parameters; every other primitive uses no_diff.
// opU is [Differentiable] so the gradient flows through whichever surface wins.
[Differentiable]
float2 mapDiff(float3 pos, float3 sphereCenter, float sphereRadius)
{
    // Floor plane: pos.y has no dependency on sphere params.
    float2 res = float2(pos.y, 0.0f);

    // Bounding box A: sphere + rhombus — same guard as map() so the bounding
    // volume is consistent between primal and differentiable paths.
    if (no_diff sdBox(pos - float3(-2.0f, 0.300000011920928955078125f, 0.25f),
                      float3(0.300000011920928955078125f, 0.300000011920928955078125f, 1.0f)) < res.x)
    {
        // AUTODIFF: sdSphere uses the optimisable sphereCenter and sphereRadius.
        res = opU(res, float2(sdSphere(pos - sphereCenter, sphereRadius), 26.8999996185302734375f));
        // Rhombus: no_diff — no dependency on sphere params.
        float3 p_rh = (pos - float3(-2.0f, 0.25f, 1.0f)).xzy;
        res = opU(res, float2(no_diff sdRhombus(p_rh,
                              0.1500000059604644775390625f,
                              0.25f,
                              0.039999999105930328369140625f,
                              0.07999999821186065673828125f), 17.0f));
    }

    // Bounding box B (torus, box-frame, cone, capped-cone, solid-angle).
    if (no_diff sdBox(pos - float3(0.0f, 0.300000011920928955078125f, -1.0f),
                      float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f)) < res.x)
    {
        float3 p15 = (pos - float3(0.0f, 0.300000011920928955078125f, 1.0f)) * float3(1.0f, -1.0f, 1.0f);
        res = opU(res, float2(no_diff sdCappedTorus(p15,
                              float2(0.86602497100830078125f, -0.5f), 0.25f,
                              0.0500000007450580596923828125f), 25.0f));
        float3 p21 = pos - float3(0.0f, 0.25f, 0.0f);
        res = opU(res, float2(no_diff sdBoxFrame(p21,
                              float3(0.300000011920928955078125f, 0.25f, 0.20000000298023223876953125f),
                              0.02500000037252902984619140625f), 16.8999996185302734375f));
        float3 p26 = pos - float3(0.0f, 0.449999988079071044921875f, -1.0f);
        res = opU(res, float2(no_diff sdCone(p26,
                              float2(0.60000002384185791015625f, 0.800000011920928955078125f),
                              0.449999988079071044921875f), 55.0f));
        float3 p31 = pos - float3(0.0f, 0.25f, -2.0f);
        res = opU(res, float2(no_diff sdCappedCone(p31, 0.25f, 0.25f,
                              0.100000001490116119384765625f), 13.6700000762939453125f));
        float3 p37 = pos - float3(0.0f, 0.0f, -3.0f);
        res = opU(res, float2(no_diff sdSolidAngle(p37,
                              float2(0.60000002384185791015625f, 0.800000011920928955078125f),
                              0.4000000059604644775390625f), 49.130001068115234375f));
    }

    // Bounding box C (torus, box, capsule, cylinder, hex-prism).
    if (no_diff sdBox(pos - float3(1.0f, 0.300000011920928955078125f, -1.0f),
                      float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f)) < res.x)
    {
        float3 p44 = (pos - float3(1.0f, 0.300000011920928955078125f, 1.0f)).xzy;
        res = opU(res, float2(no_diff sdTorus(p44,
                              float2(0.25f, 0.0500000007450580596923828125f)), 7.099999904632568359375f));
        float3 p48 = pos - float3(1.0f, 0.25f, 0.0f);
        res = opU(res, float2(no_diff sdBox(p48,
                              float3(0.300000011920928955078125f, 0.25f, 0.100000001490116119384765625f)), 3.0f));
        float3 p52 = pos - float3(1.0f, 0.0f, -1.0f);
        res = opU(res, float2(no_diff sdCapsule(p52,
                              float3(-0.100000001490116119384765625f, 0.100000001490116119384765625f, -0.100000001490116119384765625f),
                              float3(0.20000000298023223876953125f, 0.4000000059604644775390625f, 0.20000000298023223876953125f),
                              0.100000001490116119384765625f), 31.8999996185302734375f));
        float3 p58 = pos - float3(1.0f, 0.25f, -2.0f);
        res = opU(res, float2(no_diff sdCylinder(p58,
                              float2(0.1500000059604644775390625f, 0.25f)), 8.0f));
        float3 p62 = pos - float3(1.0f, 0.20000000298023223876953125f, -3.0f);
        res = opU(res, float2(no_diff sdHexPrism(p62,
                              float2(0.20000000298023223876953125f, 0.0500000007450580596923828125f)),
                              18.3999996185302734375f));
    }

    // Bounding box D (pyramid, octahedron, tri-prism, ellipsoid, horseshoe).
    if (no_diff sdBox(pos - float3(-1.0f, 0.3499999940395355224609375f, -1.0f),
                      float3(0.3499999940395355224609375f, 0.3499999940395355224609375f, 2.5f)) < res.x)
    {
        float3 p68 = pos - float3(-1.0f, -0.60000002384185791015625f, -3.0f);
        res = opU(res, float2(no_diff sdPyramid(p68, 1.0f), 13.56000041961669921875f));
        float3 p72 = pos - float3(-1.0f, 0.1500000059604644775390625f, -2.0f);
        res = opU(res, float2(no_diff sdOctahedron(p72, 0.3499999940395355224609375f),
                              23.5599994659423828125f));
        float3 p76 = pos - float3(-1.0f, 0.1500000059604644775390625f, -1.0f);
        float2 h76 = float2(0.300000011920928955078125f, 0.0500000007450580596923828125f);
        res = opU(res, float2(no_diff sdTriPrism(p76, h76), 43.5f));
        float3 p80 = pos - float3(-1.0f, 0.25f, 0.0f);
        res = opU(res, float2(no_diff sdEllipsoid(p80,
                              float3(0.20000000298023223876953125f, 0.25f, 0.0500000007450580596923828125f)),
                              43.1699981689453125f));
        float3 p84 = pos - float3(-1.0f, 0.25f, 1.0f);
        res = opU(res, float2(no_diff sdHorseshoe(p84,
                              float2(0.2674988210201263427734375f, 0.963558197021484375f),
                              0.20000000298023223876953125f, 0.300000011920928955078125f,
                              float2(0.02999999932944774627685546875f, 0.07999999821186065673828125f)),
                              11.5f));
    }

    // Bounding box E (octagon-prism, cylinders, capped-cones, round-cones).
    if (no_diff sdBox(pos - float3(2.0f, 0.300000011920928955078125f, -1.0f),
                      float3(0.3499999940395355224609375f, 0.300000011920928955078125f, 2.5f)) < res.x)
    {
        float3 p93 = pos - float3(2.0f, 0.20000000298023223876953125f, -3.0f);
        res = opU(res, float2(no_diff sdOctogonPrism(p93,
                              0.20000000298023223876953125f, 0.0500000007450580596923828125f),
                              51.799999237060546875f));
        float3 p98 = pos - float3(2.0f, 0.14000000059604644775390625f, -2.0f);
        res = opU(res, float2(no_diff sdCylinder(p98,
                              float3(0.100000001490116119384765625f, -0.100000001490116119384765625f, 0.0f),
                              float3(-0.20000000298023223876953125f, 0.3499999940395355224609375f, 0.100000001490116119384765625f),
                              0.07999999821186065673828125f), 31.200000762939453125f));
        float3 p104 = pos - float3(2.0f, 0.0900000035762786865234375f, -1.0f);
        res = opU(res, float2(no_diff sdCappedCone(p104,
                              float3(0.100000001490116119384765625f, 0.0f, 0.0f),
                              float3(-0.20000000298023223876953125f, 0.4000000059604644775390625f, 0.100000001490116119384765625f),
                              0.1500000059604644775390625f, 0.0500000007450580596923828125f),
                              46.09999847412109375f));
        float3 p111 = pos - float3(2.0f, 0.1500000059604644775390625f, 0.0f);
        res = opU(res, float2(no_diff sdRoundCone(p111,
                              float3(0.100000001490116119384765625f, 0.0f, 0.0f),
                              float3(-0.100000001490116119384765625f, 0.3499999940395355224609375f, 0.100000001490116119384765625f),
                              0.1500000059604644775390625f, 0.0500000007450580596923828125f),
                              51.700000762939453125f));
        float3 p118 = pos - float3(2.0f, 0.20000000298023223876953125f, 1.0f);
        res = opU(res, float2(no_diff sdRoundCone(p118,
                              0.20000000298023223876953125f, 0.100000001490116119384765625f,
                              0.300000011920928955078125f), 37.0f));
    }

    return res;
}

// AUTODIFF CHANGE 4: calcNormalDiff — tetrahedral finite-diff normal using mapDiff.
// KNOWN LIMITATION: ∂normal/∂sphereRadius ≈ 0 because ∂sdSphere/∂r = −1 for all
// stencil offsets; the sum cancels (same as documented in sphere_gradient.slang).
// ∂normal/∂sphereCenter is non-zero and gives a useful gradient signal.
[Differentiable]
float3 calcNormalDiff(float3 pos, float3 sphereCenter, float sphereRadius)
{
    float3 n = 0.0f.xxx;
    for (int i = 0; i < 4; i++)
    {
        float3 e = ((float3(float(((i + 3) >> 1) & 1), float((i >> 1) & 1), float(i & 1)) * 2.0f) - 1.0f.xxx) * 0.577300012111663818359375f;
        n += e * mapDiff(pos + e * 0.0005000000237487256526947021484375f,
                         sphereCenter, sphereRadius).x;
    }
    return normalize(n);
}

// AUTODIFF CHANGE 5: raycastDiff — sphere-trace using mapDiff.
// t accumulates ∂t/∂(sphereCenter, sphereRadius) through the march loop,
// which is the main gradient path for hit-position-dependent effects.
[Differentiable]
float2 raycastDiff(no_diff float3 ro, no_diff float3 rd,
                   float3 sphereCenter, float sphereRadius)
{
    float2 res = (-1.0f).xx;
    float tmin = 1.0f;
    float tmax = 20.0f;

    // Floor plane intersection (no_diff — no sphere param dependency).
    float tp1 = no_diff ((0.0f - ro.y) / rd.y);
    if (tp1 > 0.0f)
    {
        tmax = min(tmax, tp1);
        res  = float2(tp1, 1.0f);
    }

    // Scene bounding-box early-out (structural, not param-dependent).
    float2 tb = no_diff iBox(ro - float3(0.0f, 0.4000000059604644775390625f, -0.5f),
                             rd, float3(2.5f, 0.4099999964237213134765625f, 3.0f));

    if (tb.x < tb.y && tb.y > 0.0f && tb.x < tmax)
    {
        tmin = max(tb.x, tmin);
        tmax = min(tb.y, tmax);
        float t    = tmin;
        bool  hit  = false;
        for (int i = 0; i < 70; i++)
        {
            if (t >= tmax) break;
            float2 h = mapDiff(ro + t * rd, sphereCenter, sphereRadius);
            if (abs(h.x) < (9.9999997473787516355514526367188e-05f * t))
            {
                res = float2(t, h.y);
                hit = true;
                break;
            }
            t += h.x;
        }
    }
    return res;
}

// AUTODIFF CHANGE 6: renderColorDiff — differentiable pixel shading.
// When diffSecondary=true, AO and soft-shadow are computed via calcAODiff /
// calcSoftshadowDiff (use mapDiff → consistent with current sphere params).
// When diffSecondary=false, they fall back to no_diff calcAO / calcSoftshadow
// (cheaper; gradient only flows through direct hit position and normal).
[Differentiable]
float3 renderColorDiff(no_diff float3 ro, no_diff float3 rd,
                       float3 sphereCenter, float sphereRadius)
{
    float3 col = float3(0.699999988079071044921875f, 0.699999988079071044921875f, 0.89999997615814208984375f)
                 - (max(rd.y, 0.0f) * 0.300000011920928955078125f).xxx;

    float2 res = raycastDiff(ro, rd, sphereCenter, sphereRadius);
    float  t   = res.x;
    float  m   = res.y;

    if (m > -0.5f)
    {
        float3 pos = ro + rd * t;

        // Normal: floor uses fixed up-vector; other surfaces use calcNormalDiff.
        // calcNormalDiff propagates ∂color/∂center but ∂color/∂radius ≈ 0.
        float3 nor;
        if (m < 1.5f)
            nor = float3(0.0f, 1.0f, 0.0f);
        else
            nor = calcNormalDiff(pos, sphereCenter, sphereRadius);

        float3 ref_v = reflect(rd, nor);

        // Base object colour from material ID (constant per object, zero gradient).
        col = 0.20000000298023223876953125f.xxx
              + (sin((m * 2.0f).xxx + float3(0.0f, 1.0f, 2.0f)) * 0.20000000298023223876953125f);

        float ks = 1.0f;
        if (m < 1.5f)
        {
            // Floor: simple checker — no sphere param dependency.
            col = 0.1500000059604644775390625f.xxx;
            ks  = 0.4000000059604644775390625f;
        }

        // AO + soft-shadow: use diff versions when diffSecondary=true so that
        // shadow/occlusion queries use mapDiff (current sphere params).
        float occ = calcAODiff(pos, nor, sphereCenter, sphereRadius);
        float3 lin = 0.0f.xxx;
        float3 lig = float3(-0.56980288028717041015625f, 0.455842316150665283203125f, -0.683763444423675537109375f);
        float3 hal = normalize(lig - rd);

        float dif = clamp(dot(nor, lig), 0.0f, 1.0f);
        float sh = calcSoftshadowDiff(pos, lig, 0.0199999995529651641845703125f, 2.5f,
                                    sphereCenter, sphereRadius);

        dif *= sh;
        float spe = pow(clamp(dot(nor, hal), 0.0f, 1.0f), 16.0f);
        spe *= dif;
        spe *= (0.039999999105930328369140625f + (0.959999978542327880859375f * pow(clamp(1.0f - dot(hal, lig), 0.0f, 1.0f), 5.0f)));
        lin += (((col * 2.2000000476837158203125f) * dif) * float3(1.2999999523162841796875f, 1.0f, 0.699999988079071044921875f));
        lin += ((float3(1.2999999523162841796875f, 1.0f, 0.699999988079071044921875f) * (5.0f * spe)) * ks);

        float dif2 = sqrt(clamp(0.5f + (0.5f * nor.y), 0.0f, 1.0f)) * occ;
        float spe2 = smoothstep(-0.20000000298023223876953125f, 0.20000000298023223876953125f, ref_v.y);
        spe2 *= dif2;
        spe2 *= (0.039999999105930328369140625f + (0.959999978542327880859375f * pow(clamp(1.0f + dot(nor, rd), 0.0f, 1.0f), 5.0f)));
        float sh2 = calcSoftshadowDiff(pos, ref_v, 0.0199999995529651641845703125f, 2.5f,
                                     sphereCenter, sphereRadius);
        spe2 *= sh2;
        lin += (((col * 0.60000002384185791015625f) * dif2) * float3(0.4000000059604644775390625f, 0.60000002384185791015625f, 1.14999997615814208984375f));
        lin += ((float3(0.4000000059604644775390625f, 0.60000002384185791015625f, 1.2999999523162841796875f) * (2.0f * spe2)) * ks);

        float dif3 = clamp(dot(nor, float3(0.6401844024658203125f, 0.0f, 0.76822125911712646484375f)), 0.0f, 1.0f)
                     * clamp(1.0f - pos.y, 0.0f, 1.0f) * occ;
        lin += (((col * 0.550000011920928955078125f) * dif3) * 0.25f.xxx);

        float dif4 = pow(clamp(1.0f + dot(nor, rd), 0.0f, 1.0f), 2.0f) * occ;
        lin += (((col * 0.25f) * dif4) * 1.0f.xxx);

        col = lin;
        // Fog: depends on t, so ∂fog/∂(sc,sr) ≠ 0 — secondary gradient path.
        col = lerp(col, float3(0.699999988079071044921875f, 0.699999988079071044921875f, 0.89999997615814208984375f),
                   (1.0f - exp((((-9.9999997473787516355514526367188e-05f) * t) * t) * t)).xxx);
    }
    return clamp(col, 0.0f.xxx, 1.0f.xxx);
}

// ── Per-pixel MSE loss ────────────────────────────────────────────────────────

// Camera setup (fixed for the reference frame, matches mainImage at time=32).
static const float3 _TA = float3(0.25f, -0.75f, -0.75f);
static const float  _T  = 32.0f;

float2 _cameraRayForUV(float2 uv, float2 resolution)
{
    // Returns packed (rd.x, rd.y) — helper only; full ray needs float3.
    // Unused; replaced by inline camera setup in the diff functions below.
    return float2(0.0f, 0.0f);
}

// AUTODIFF CHANGE 7: msePixel — differentiable per-pixel MSE loss.
// diffSecondary: when true, AO and soft-shadow use mapDiff (calcAODiff /
// calcSoftshadowDiff); when false, they fall back to the primal map().
[Differentiable]
float msePixel(no_diff float2 uv, no_diff float2 resolution,
               float3 sphereCenter, float sphereRadius,
               no_diff float3 refColor)
{
    // Reconstruct the same camera as mainImage (iTime=32, iMouse=0).
    float3 ro = _TA + float3(4.5f * cos(0.100000001490116119384765625f * _T),
                             2.2000000476837158203125f,
                             4.5f * sin(0.100000001490116119384765625f * _T));
    float3x3 ca = no_diff setCamera(ro, _TA, 0.0f);

    float2 p = (uv * 2.0f - 1.0f) * float2(resolution.x / resolution.y, -1.0f);
    float3 rd = mul(normalize(float3(p, 2.5f)), ca);

    float3 color = renderColorDiff(ro, rd, sphereCenter, sphereRadius);
    color = pow(max(color, 0.0f.xxx), 0.4544999897480010986328125f.xxx);
    float3 diff = color - refColor;
    return dot(diff, diff);
}

// Primal render with optimisable sphere params (no SSAA for speed).
float4 renderPixelOpt(float2 uv, float2 resolution,
                      float3 sphereCenter, float sphereRadius)
{
    float3 ro = _TA + float3(4.5f * cos(0.100000001490116119384765625f * _T),
                             2.2000000476837158203125f,
                             4.5f * sin(0.100000001490116119384765625f * _T));
    float3x3 ca = setCamera(ro, _TA, 0.0f);
    float2 p = (uv * 2.0f - 1.0f) * float2(resolution.x / resolution.y, -1.0f);
    float3 rd = mul(normalize(float3(p, 2.5f)), ca);
    float3 col = renderColorDiff(ro, rd, sphereCenter, sphereRadius);
    col = pow(max(col, 0.0f.xxx), 0.4544999897480010986328125f.xxx);
    return float4(col, 1.0f);
}

// Per-pixel gradient: bwd_diff of msePixel w.r.t. sphereCenter and sphereRadius.
// Returns float4(.xyz = ∂L/∂center, .w = ∂L/∂radius).  Sum over all pixels / N.
float4 perPixelGradients(float2 uv, float2 resolution,
                         float3 sphereCenter, float sphereRadius,
                         float3 refColor)
{
    var dpCenter = diffPair(sphereCenter, float3(0.0f, 0.0f, 0.0f));
    var dpRadius = diffPair(sphereRadius, 0.0f);
    bwd_diff(msePixel)(uv, resolution, dpCenter, dpRadius, refColor, 1.0f);
    return float4(dpCenter.d, dpRadius.d);
}

/*
// Set secondary gradients for AO and soft shadow to zero
[BackwardDerivativeOf(calcAODiff)]
void bwd_calcAODiff(inout DifferentialPair<float3> pos, 
                    inout DifferentialPair<float3> nor, 
                    inout DifferentialPair<float3> sphereCenter, 
                    inout DifferentialPair<float> sphereRadius, 
                    float occ)
{
    let center_p = sphereCenter.p;
    let radius_p = sphereRadius.p;

    // No secondary gradient for AO.
    sphereCenter = DifferentialPair<float3>(center_p, float3(0.0f, 0.0f, 0.0f));
    sphereRadius = DifferentialPair<float>(radius_p, 0.0f);
}

// Set secondary gradients for AO and soft shadow to zero
[BackwardDerivativeOf(calcSoftshadowDiff)]
void bwd_calcSoftshadowDiff(inout DifferentialPair<float3> ro, 
                            inout DifferentialPair<float3> rd,
                            float mint, float tmax_in,
                            inout DifferentialPair<float3> sphereCenter, 
                            inout DifferentialPair<float> sphereRadius, 
                            float shadow)
{
    let center_p = sphereCenter.p;
    let radius_p = sphereRadius.p;

    // No secondary gradient for AO.
    sphereCenter = DifferentialPair<float3>(center_p, float3(0.0f, 0.0f, 0.0f));
    sphereRadius = DifferentialPair<float>(radius_p, 0.0f);
}*/