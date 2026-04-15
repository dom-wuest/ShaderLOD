// Differentiable sphere rendering for parameter optimisation.
//
// Scene: fixed box + sphere whose center (float3) and radius (float) are the
// parameters we want to recover by minimising MSE against a reference image.
//
// Two public functions are exported to Python:
//
//   renderForward(uv, aspect, center, radius) → float4
//       Plain primal render, used for visualisation.
//
//   perPixelGradients(uv, aspect, center, radius, refColor) → float4
//       Runs bwd_diff on the per-pixel MSE loss and returns the gradient
//       contribution from this pixel as float4(.xyz=∂L/∂center, .w=∂L/∂radius).
//       Python sums these across all pixels to get the total gradient.

import slangpy;

// ── Scene constants ───────────────────────────────────────────────────────────
static const float3 BOX_CENTER       = float3( 0.55, -0.3, 1.2);
static const float3 BOX_HALF_EXTENTS = float3( 0.4,  0.4, 0.4);
static const float3 SPHERE_COLOR     = float3(0.4, 0.7, 1.0);
static const float3 BOX_COLOR        = float3(0.9, 0.5, 0.2);
static const float3 BG_COLOR         = float3(0.05, 0.05, 0.1);

// ── SDFs ─────────────────────────────────────────────────────────────────────

// [Differentiable] w.r.t. BOTH center and radius.
[Differentiable]
float sdfSphere(float3 p, float3 center, float radius)
{
    return length(p - center) - radius;
}

// Box SDF — not differentiable w.r.t. the sphere parameters.
float sdfBox(float3 p, float3 center, float3 h)
{
    float3 q = abs(p - center) - h;
    return length(max(q, float3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// ── Box helpers (non-differentiable, always called via no_diff) ───────────────

float3 calcBoxNormal(float3 p)
{
    const float eps = 0.0005;
    return normalize(float3(
        sdfBox(p + float3(eps,0,0), BOX_CENTER, BOX_HALF_EXTENTS) - sdfBox(p - float3(eps,0,0), BOX_CENTER, BOX_HALF_EXTENTS),
        sdfBox(p + float3(0,eps,0), BOX_CENTER, BOX_HALF_EXTENTS) - sdfBox(p - float3(0,eps,0), BOX_CENTER, BOX_HALF_EXTENTS),
        sdfBox(p + float3(0,0,eps), BOX_CENTER, BOX_HALF_EXTENTS) - sdfBox(p - float3(0,0,eps), BOX_CENTER, BOX_HALF_EXTENTS)
    ));
}

float3 shadeBox(float3 p, float3 normal, float3 ro)
{
    float3 lightDir = normalize(float3(1.0, 2.0, 2.0));
    float3 viewDir  = normalize(ro - p);
    float3 halfDir  = normalize(lightDir + viewDir);
    float  diffuse  = max(0.0, dot(normal, lightDir));
    float  specular = pow(max(0.0, dot(normal, halfDir)), 48.0);
    return BOX_COLOR * (0.05 + diffuse * 0.9) + float3(0.3) * specular;
}

// ── Differentiable sphere shading ─────────────────────────────────────────────

[Differentiable]
float3 shadeSphere(float3 p, float3 normal, no_diff float3 ro)
{
    float3 lightDir = normalize(float3(1.0, 2.0, 2.0));
    float3 viewDir  = normalize(ro - p);
    float3 halfDir  = normalize(lightDir + viewDir);
    float  diffuse  = max(0.0, dot(normal, lightDir));
    float  specular = pow(max(0.0, dot(normal, halfDir)), 48.0);
    return SPHERE_COLOR * (0.05 + diffuse * 0.9) + float3(0.3) * specular;
}

// ── Differentiable render ─────────────────────────────────────────────────────
// Differentiable w.r.t. sphereCenter and sphereRadius.
// The box is a fixed obstacle — sdfBox is always called with no_diff to give
// zero derivatives w.r.t. the sphere parameters on box-hit pixels.

[Differentiable]
float3 renderPixelDiff(no_diff float2 uv, no_diff float aspectRatio,
                       float3 sphereCenter, float sphereRadius)
{
    float2 ndc = uv * 2.0 - 1.0;
    ndc.x *= aspectRatio;
    ndc.y  = -ndc.y;

    float3 ro = float3(0.0, 0.0, 3.0);
    float3 rd = normalize(float3(ndc.x, ndc.y, -1.5));

    float t   = 0.0;
    bool  hit = false;
    for (int i = 0; i < 128; i++) {
        float dSphere = sdfSphere(ro + t * rd, sphereCenter, sphereRadius);
        float dBox    = no_diff sdfBox(ro + t * rd, BOX_CENTER, BOX_HALF_EXTENTS);
        float d       = min(dSphere, dBox);
        if (d < 0.001) { hit = true; break; }
        t += d;
        if (t > 50.0) break;
    }

    if (!hit) return BG_COLOR;

    float3 p      = ro + t * rd;
    float  dSphere = sdfSphere(p, sphereCenter, sphereRadius);  // for hit-object test
    float  dBox    = no_diff sdfBox(p, BOX_CENTER, BOX_HALF_EXTENTS);

    if (dBox < dSphere) {
        // Box hit — colour has no dependency on sphere parameters.
        float3 n = no_diff calcBoxNormal(p);
        return no_diff shadeBox(p, n, ro);
    }

    // Sphere hit — analytical normal; both p and sphereCenter contribute.
    float3 normal = normalize(p - sphereCenter);
    return shadeSphere(p, normal, ro);
}

// ── Per-pixel MSE loss ────────────────────────────────────────────────────────
// Returns ||render(uv) − ref||²  for this pixel.
// refColor is no_diff (it is the fixed target, not a parameter).

[Differentiable]
float msePixel(no_diff float2 uv, no_diff float aspectRatio,
               float3 sphereCenter, float sphereRadius,
               no_diff float3 refColor)
{
    float3 color = renderPixelDiff(uv, aspectRatio, sphereCenter, sphereRadius);
    float3 diff  = color - refColor;
    return dot(diff, diff);
}

// ── Public API ────────────────────────────────────────────────────────────────

// Primal render — no autodiff overhead, used for visualisation each step.
float4 renderForward(float2 uv, float aspectRatio,
                     float3 sphereCenter, float sphereRadius)
{
    return float4(renderPixelDiff(uv, aspectRatio, sphereCenter, sphereRadius), 1.0);
}

// Per-pixel gradient: d(||render − ref||²)/d(sphereCenter, sphereRadius).
// Python sums the returned float4 across (H, W) pixels and divides by N to
// obtain d(MSE)/d(center) and d(MSE)/d(radius).
float4 perPixelGradients(float2 uv, float aspectRatio,
                          float3 sphereCenter, float sphereRadius,
                          float3 refColor)
{
    var dpCenter = diffPair(sphereCenter, float3(0.0, 0.0, 0.0));
    var dpRadius = diffPair(sphereRadius, 0.0f);

    // Backpropagate through msePixel with unit seed (we want ∂(loss)/∂params).
    bwd_diff(msePixel)(uv, aspectRatio, dpCenter, dpRadius, refColor, 1.0f);

    return float4(dpCenter.d, dpRadius.d);
}
