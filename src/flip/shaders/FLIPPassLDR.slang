// Thin wrapper that selects the LDR-FLIP configuration and includes the
// unmodified NVIDIA FLIPPass.cs.slang. Loaded by FLIPTextureMetricGPU via slangpy.
// We use #include (preprocessor) rather than `import` so the TONE_MAPPER macro
// is visible during FLIPPass.cs.slang's preprocessing.

// 0 = ACES (see ToneMappers.slang). The value is irrelevant in LDR mode but the
// shader's static const kHDRFLIPToneMapper still references this macro.
#define TONE_MAPPER 0

#include "FLIPPass.cs.slang"
