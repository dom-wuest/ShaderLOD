// Differentiable sphere + box rendering via Slang's forward-mode autodiff.
//
// Scene: unit sphere at origin + axis-aligned box partially in front of it.
// We differentiate w.r.t. sphereRadius only; the box is a fixed obstacle.
//
// Two gradient variants are exported to let the caller compare normal methods:
//
//   renderSphereGradientAnalytical – uses  normalize(p − center)  for the
//       sphere normal.  Correctly propagates d(normal)/d(radius) because the
//       expression depends on p, which moves with sphereRadius.
//
//   renderSphereGradientFiniteDiff – uses central-difference sampling of the
//       combined scene SDF for the sphere normal.  All sample pairs produce
//       ∂sdf/∂r = −1 and the differences cancel to zero, so this variant
//       gives ≈ 0 gradient even on sphere pixels.
//
// Required changes vs. a plain copy of sphere_render.slang are documented
// at each site below.

import slangpy;

// ── Scene constants (must match sphere_render.slang) ─────────────────────────
static const float3 SPHERE_CENTER    = float3( 0.0,  0.0, 0.0);
static const float3 BOX_CENTER       = float3( 0.55, -0.3, 1.2);
static const float3 BOX_HALF_EXTENTS = float3( 0.4,  0.4, 0.4);
static const float3 SPHERE_COLOR     = float3(0.4, 0.7, 1.0);
static const float3 BOX_COLOR        = float3(0.9, 0.5, 0.2);
static const float3 BG_COLOR         = float3(0.05, 0.05, 0.1);

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE 1: [Differentiable] on sdfSphere.
// Required because it is called inside the [Differentiable] march loop.
// Body is unchanged from sphere_render.slang.
// ─────────────────────────────────────────────────────────────────────────────
[Differentiable]
float sdfSphere(float3 p, float3 center, float radius)
{
    return length(p - center) - radius;
}

// Box SDF – NOT [Differentiable].  The box has no dependency on sphereRadius,
// so we always call it with `no_diff` inside differentiable functions, giving
// its result a zero derivative w.r.t. sphereRadius.
float sdfBox(float3 p, float3 center, float3 h)
{
    float3 q = abs(p - center) - h;
    return length(max(q, float3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// ─────────────────────────────────────────────────────────────────────────────
// Combined scene SDF for use inside differentiable code.
// sdfSphere carries its derivative; sdfBox is detached via `no_diff`.
//
// In the march loop this means:
//   • sphere-closer steps:  ∂d/∂r = ∂(sdfSphere)/∂r  (non-zero) ✓
//   • box-closer steps:     ∂d/∂r = ∂(no_diff sdfBox)/∂r = 0
//     → accumulated ∂t/∂r freezes; box pixels end up with whatever ∂t/∂r
//       was built up before the box took over, but we discard it by using
//       `no_diff` for all box-hit shading (see computeColor below).
// ─────────────────────────────────────────────────────────────────────────────
[Differentiable]
float sdfScene(float3 p, float sphereRadius)
{
    float dSphere = sdfSphere(p, SPHERE_CENTER, sphereRadius);
    float dBox    = no_diff sdfBox(p, BOX_CENTER, BOX_HALF_EXTENTS);
    return min(dSphere, dBox);
}

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE 2a: Analytical normal – normalize(p − center).
//
// This correctly depends on p, which moves with t, which moves with radius.
// d(normal)/d(radius) ≠ 0, giving a meaningful shading gradient.
// ─────────────────────────────────────────────────────────────────────────────
[Differentiable]
float3 calcNormalAnalytical(float3 p, float3 center, float sphereRadius)
{
    return normalize(p - center);
}

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE 2b: Finite-difference normal of the combined scene SDF.
//
// For sphere pixels, every sdfScene sample has ∂(scene)/∂r = ∂(sdfSphere)/∂r
// = −1 (constant, independent of the sample offset).  When the pairs are
// subtracted the −1 values cancel:
//     ∂n.x/∂r = [ ∂sdfScene(p+ε)/∂r − ∂sdfScene(p−ε)/∂r ] / (2ε)
//             = [ (−1) − (−1) ] / (2ε)  =  0
// All components are zero, so the shading gradient is ≈ 0 on sphere pixels.
// ─────────────────────────────────────────────────────────────────────────────
[Differentiable]
float3 calcNormalFiniteDiff(float3 p, float sphereRadius)
{
    const float eps = 0.0005;
    return normalize(float3(
        sdfScene(p + float3(eps, 0, 0), sphereRadius) - sdfScene(p - float3(eps, 0, 0), sphereRadius),
        sdfScene(p + float3(0, eps, 0), sphereRadius) - sdfScene(p - float3(0, eps, 0), sphereRadius),
        sdfScene(p + float3(0, 0, eps), sphereRadius) - sdfScene(p - float3(0, 0, eps), sphereRadius)
    ));
}

// Box normal via finite differences of sdfBox only (not [Differentiable];
// used exclusively for box-hit pixels where gradient is forced to zero).
float3 calcBoxNormal(float3 p)
{
    const float eps = 0.0005;
    return normalize(float3(
        sdfBox(p + float3(eps, 0, 0), BOX_CENTER, BOX_HALF_EXTENTS) - sdfBox(p - float3(eps, 0, 0), BOX_CENTER, BOX_HALF_EXTENTS),
        sdfBox(p + float3(0, eps, 0), BOX_CENTER, BOX_HALF_EXTENTS) - sdfBox(p - float3(0, eps, 0), BOX_CENTER, BOX_HALF_EXTENTS),
        sdfBox(p + float3(0, 0, eps), BOX_CENTER, BOX_HALF_EXTENTS) - sdfBox(p - float3(0, 0, eps), BOX_CENTER, BOX_HALF_EXTENTS)
    ));
}

// Differentiable Phong shading (sphere hits only).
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

// Non-differentiable Phong shading for box hits.
// Called via `no_diff` so its return value has zero derivative w.r.t. radius.
float3 shadeBox(float3 p, float3 normal, float3 ro)
{
    float3 lightDir = normalize(float3(1.0, 2.0, 2.0));
    float3 viewDir  = normalize(ro - p);
    float3 halfDir  = normalize(lightDir + viewDir);
    float  diffuse  = max(0.0, dot(normal, lightDir));
    float  specular = pow(max(0.0, dot(normal, halfDir)), 48.0);
    return BOX_COLOR * (0.05 + diffuse * 0.9) + float3(0.3) * specular;
}

// ─────────────────────────────────────────────────────────────────────────────
// CHANGE 3: Differentiable colour function.
//
// analyticalNormal (no_diff bool) selects which normal method to use for
// sphere hits.  Because it is `no_diff`, Slang uses the primal value for
// branch selection and does not differentiate through the choice itself.
//
// Box hits return a colour computed entirely with `no_diff` calls, forcing
// ∂(boxColour)/∂(sphereRadius) = 0 regardless of any ∂t/∂r that may have
// accumulated during the march.
//
// CHANGE 3a: bool hit flag instead of t = −1.0.
//   Overwriting t with −1.0 would replace its accumulated derivative with 0,
//   erasing all gradient information.  The flag leaves t intact.
// ─────────────────────────────────────────────────────────────────────────────
[Differentiable]
float3 computeColor(no_diff float2 uv, no_diff float aspectRatio,
                    float sphereRadius, no_diff bool analyticalNormal)
{
    float2 ndc = uv * 2.0 - 1.0;
    ndc.x *= aspectRatio;
    ndc.y  = -ndc.y;

    float3 ro = float3(0.0, 0.0, 3.0);
    float3 rd = normalize(float3(ndc.x, ndc.y, -1.5));

    // Iterative ray march against the combined differentiable scene SDF.
    float t   = 0.0;
    bool  hit = false;                          // ← CHANGE 3a
    for (int i = 0; i < 128; i++) {
        float d = sdfScene(ro + t * rd, sphereRadius);
        if (d < 0.001) { hit = true; break; }
        t += d;
        if (t > 50.0) break;
    }

    if (!hit) return BG_COLOR;                  // constant → zero gradient

    float3 p = ro + t * rd;

    // Determine hit object — result used only for branching (boolean test),
    // so any derivative computed for dSphere is naturally unused and harmless.
    // sdfSphere is [Differentiable] so `no_diff` prefix is not allowed on it;
    // sdfBox is not [Differentiable] so `no_diff` is required there.
    float dSphere = sdfSphere(p, SPHERE_CENTER, sphereRadius);
    float dBox    = no_diff sdfBox(p, BOX_CENTER, BOX_HALF_EXTENTS);

    if (dBox < dSphere) {
        // Box hit: shading must not depend on sphereRadius.
        // `no_diff` on both calls forces ∂(result)/∂(sphereRadius) = 0.
        float3 n = no_diff calcBoxNormal(p);
        return no_diff shadeBox(p, n, ro);
    }

    // Sphere hit: full differentiable gradient.
    float3 normal = analyticalNormal
        ? calcNormalAnalytical(p, SPHERE_CENTER, sphereRadius)  // CHANGE 2a
        : calcNormalFiniteDiff(p, sphereRadius);                 // CHANGE 2b
    return shadeSphere(p, normal, ro);
}

// ─────────────────────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────────────────────

// Primal render (no autodiff overhead).
float4 renderSphere(float2 uv, float aspectRatio, float sphereRadius)
{
    return float4(computeColor(uv, aspectRatio, sphereRadius, true), 1.0);
}

// Gradient with ANALYTICAL normal: ∂colour/∂radius propagates correctly
// through the hit-point movement.  Sphere pixels show non-zero gradient.
float4 renderSphereGradientAnalytical(float2 uv, float aspectRatio, float sphereRadius)
{
    DifferentialPair<float3> r =
        fwd_diff(computeColor)(uv, aspectRatio, diffPair(sphereRadius, 1.0f), true);
    return float4(r.d, length(r.d));
}

// Gradient with FINITE-DIFF normal: ∂sdf/∂r cancels in every normal sample,
// so sphere pixels report ≈ 0 gradient.  Useful as a baseline for comparison.
float4 renderSphereGradientFiniteDiff(float2 uv, float aspectRatio, float sphereRadius)
{
    DifferentialPair<float3> r =
        fwd_diff(computeColor)(uv, aspectRatio, diffPair(sphereRadius, 1.0f), false);
    return float4(r.d, length(r.d));
}
