/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/

// Minimal subset of Falcor's Utils/Color/ColorHelpers.slang needed by FLIPPass.cs.slang.
// Functions retained: sRGBToLinear, linearRGBToYCxCz, YCxCzToLinearRGB, linearRGBToCIELab.
// Supporting helpers retained: linearRGBToXYZ, XYZToLinearRGB, XYZToCIELab, XYZToYCxCz, YCxCzToXYZ.

static const float3 kD65ReferenceIlluminant = float3(0.950428545, 1.000000000, 1.088900371);
static const float3 kInvD65ReferenceIlluminant = float3(1.052156925, 1.000000000, 0.918357670);

float sRGBToLinear(float srgb)
{
    if (srgb <= 0.04045f)
    {
        return srgb * (1.0f / 12.92f);
    }
    else
    {
        return pow((srgb + 0.055f) * (1.0f / 1.055f), 2.4f);
    }
}

float3 sRGBToLinear(float3 srgb)
{
    return float3(sRGBToLinear(srgb.x), sRGBToLinear(srgb.y), sRGBToLinear(srgb.z));
}

float3 linearRGBToXYZ(float3 linColor)
{
    // Source: https://www.image-engineering.de/library/technotes/958-how-to-convert-between-srgb-and-ciexyz
    // Assumes D65 standard illuminant.
    const float a11 = 10135552.0f / 24577794.0f;
    const float a12 = 8788810.0f / 24577794.0f;
    const float a13 = 4435075.0f / 24577794.0f;
    const float a21 = 2613072.0f / 12288897.0f;
    const float a22 = 8788810.0f / 12288897.0f;
    const float a23 = 887015.0f / 12288897.0f;
    const float a31 = 1425312.0f / 73733382.0f;
    const float a32 = 8788810.0f / 73733382.0f;
    const float a33 = 70074185.0f / 73733382.0f;

    float3 xyzColor;
    xyzColor.r = a11 * linColor.r + a12 * linColor.g + a13 * linColor.b;
    xyzColor.g = a21 * linColor.r + a22 * linColor.g + a23 * linColor.b;
    xyzColor.b = a31 * linColor.r + a32 * linColor.g + a33 * linColor.b;

    return xyzColor;
}

float3 XYZToLinearRGB(float3 xyzColor)
{
    // Return values in linear RGB, assuming D65 standard illuminant.
    const float a11 = 3.241003275f;
    const float a12 = -1.537398934f;
    const float a13 = -0.498615861f;
    const float a21 = -0.969224334f;
    const float a22 = 1.875930071f;
    const float a23 = 0.041554224f;
    const float a31 = 0.055639423f;
    const float a32 = -0.204011202f;
    const float a33 = 1.057148933f;

    float3 linColor;
    linColor.r = a11 * xyzColor.r + a12 * xyzColor.g + a13 * xyzColor.b;
    linColor.g = a21 * xyzColor.r + a22 * xyzColor.g + a23 * xyzColor.b;
    linColor.b = a31 * xyzColor.r + a32 * xyzColor.g + a33 * xyzColor.b;

    return linColor;
}

float3 XYZToCIELab(float3 xyzColor)
{
    // The default illuminant is D65.
    float3 tmpColor = xyzColor * kInvD65ReferenceIlluminant;

    float delta = 6.0f / 29.0f;
    float deltaSquare = delta * delta;
    float deltaCube = delta * deltaSquare;
    float factor = 1.0f / (3.0f * deltaSquare);
    float term = 4.0f / 29.0f;

    tmpColor.r = (tmpColor.r > deltaCube ? pow(tmpColor.r, 1.0f / 3.0f) : factor * tmpColor.r + term);
    tmpColor.g = (tmpColor.g > deltaCube ? pow(tmpColor.g, 1.0f / 3.0f) : factor * tmpColor.g + term);
    tmpColor.b = (tmpColor.b > deltaCube ? pow(tmpColor.b, 1.0f / 3.0f) : factor * tmpColor.b + term);

    float3 labColor;
    labColor.r = 116.0f * tmpColor.g - 16.0f;
    labColor.g = 500.0f * (tmpColor.r - tmpColor.g);
    labColor.b = 200.0f * (tmpColor.g - tmpColor.b);

    return labColor;
}

float3 XYZToYCxCz(float3 xyzColor)
{
    // The default illuminant is D65.
    float3 tmpColor = xyzColor * kInvD65ReferenceIlluminant;

    float3 ycxczColor;
    ycxczColor.x = 116.0f * tmpColor.g - 16.0f;
    ycxczColor.y = 500.0f * (tmpColor.r - tmpColor.g);
    ycxczColor.z = 200.0f * (tmpColor.g - tmpColor.b);

    return ycxczColor;
}

float3 YCxCzToXYZ(float3 ycxczColor)
{
    // The default illuminant is D65.
    float Y = (ycxczColor.r + 16.0f) / 116.0f;
    float X = ycxczColor.g / 500.0f + Y;
    float Z = Y - ycxczColor.b / 200.0f;

    return float3(X, Y, Z) * kD65ReferenceIlluminant;
}

float3 linearRGBToCIELab(float3 lColor)
{
    return XYZToCIELab(linearRGBToXYZ(lColor));
}

float3 YCxCzToLinearRGB(float3 ycxczColor)
{
    return XYZToLinearRGB(YCxCzToXYZ(ycxczColor));
}

float3 linearRGBToYCxCz(float3 lColor)
{
    return XYZToYCxCz(linearRGBToXYZ(lColor));
}
