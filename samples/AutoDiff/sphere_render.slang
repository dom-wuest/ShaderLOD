// Sphere + box ray-marching shader.
// A unit sphere at the origin, and an axis-aligned box partially in front of it.

struct PC {
    float2 iResolution;
    float2 iMouse;
    float  iTime;
    int    iFrame;
};
ConstantBuffer<PC> pc;

// ── Scene constants ────────────────────────────────────────────────────────────
static const float3 SPHERE_CENTER    = float3( 0.0,  0.0, 0.0);
static const float  SPHERE_RADIUS    = 1.0;
static const float3 SPHERE_COLOR     = float3(0.4, 0.7, 1.0);

// Box sits between the camera (z=3) and the sphere (z=0), offset to lower-right
// so that it partially occludes the sphere.
static const float3 BOX_CENTER       = float3( 0.55, -0.3, 1.2);
static const float3 BOX_HALF_EXTENTS = float3( 0.4,  0.4, 0.4);
static const float3 BOX_COLOR        = float3(0.9, 0.5, 0.2);

// ── SDFs ──────────────────────────────────────────────────────────────────────
float sdfSphere(float3 p, float3 center, float radius) {
    return length(p - center) - radius;
}

float sdfBox(float3 p, float3 center, float3 h) {
    float3 q = abs(p - center) - h;
    return length(max(q, float3(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// Combined scene SDF: closest surface wins.
float sdfScene(float3 p) {
    return min(
        sdfSphere(p, SPHERE_CENTER, SPHERE_RADIUS),
        sdfBox(p, BOX_CENTER, BOX_HALF_EXTENTS)
    );
}

// ── Normal (central-difference finite differences of sdfScene) ────────────────
float3 calcNormal(float3 p) {
    const float eps = 0.0005;
    return normalize(float3(
        sdfScene(p + float3(eps, 0, 0)) - sdfScene(p - float3(eps, 0, 0)),
        sdfScene(p + float3(0, eps, 0)) - sdfScene(p - float3(0, eps, 0)),
        sdfScene(p + float3(0, 0, eps)) - sdfScene(p - float3(0, 0, eps))
    ));
}

// ── Ray march ─────────────────────────────────────────────────────────────────
float rayMarch(float3 ro, float3 rd) {
    float t = 0.0;
    for (int i = 0; i < 128; i++) {
        float d = sdfScene(ro + t * rd);
        if (d < 0.001) return t;
        t += d;
        if (t > 50.0) break;
    }
    return -1.0;
}

// ── Phong shading ─────────────────────────────────────────────────────────────
float3 shade(float3 p, float3 normal, float3 baseColor, float3 ro) {
    float3 lightDir = normalize(float3(1.0, 2.0, 2.0));
    float3 viewDir  = normalize(ro - p);
    float3 halfDir  = normalize(lightDir + viewDir);
    float  diffuse  = max(0.0, dot(normal, lightDir));
    float  specular = pow(max(0.0, dot(normal, halfDir)), 48.0);
    return baseColor * (0.05 + diffuse * 0.9) + float3(0.3) * specular;
}

// ── Vertex / Fragment ─────────────────────────────────────────────────────────
struct VertexOutput {
    float4 position : SV_POSITION;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vertex_main(float2 position : POSITION) {
    VertexOutput output;
    output.position = float4(position, 0.0, 1.0);
    output.uv = position * 0.5 + 0.5;
    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    float2 fragCoord = input.uv * pc.iResolution;
    float2 ndc = (fragCoord * 2.0 - pc.iResolution) / pc.iResolution.y;

    float3 ro = float3(0.0, 0.0, 3.0);
    float3 rd = normalize(float3(ndc.x, ndc.y, -1.5));

    float  t = rayMarch(ro, rd);
    float3 color;
    if (t < 0.0) {
        color = float3(0.05, 0.05, 0.1) + 0.04 * (1.0 - clamp(length(ndc) * 0.5, 0.0, 1.0));
    } else {
        float3 p      = ro + t * rd;
        float3 normal = calcNormal(p);

        // Pick object colour based on which SDF is smaller at the hit point.
        float  dS        = sdfSphere(p, SPHERE_CENTER, SPHERE_RADIUS);
        float  dB        = sdfBox(p, BOX_CENTER, BOX_HALF_EXTENTS);
        float3 baseColor = (dB < dS) ? BOX_COLOR : SPHERE_COLOR;

        color = shade(p, normal, baseColor, ro);
    }
    return float4(color, 1.0);
}
