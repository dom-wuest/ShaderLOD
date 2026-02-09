#define MODEL_TYPE rtxns::ModuleChain<half, 2, 12, 3, rtxns::FrequencyEncoding<half, 2, 3>, rtxns::InferenceMLPModule<half, 4, 12, 32, 3, CoopVecComponentType::Float16, rtxns::mlp::LeakyReLUAct<half, 32>, rtxns::mlp::SigmoidAct<half, 3>>>
#define MODEL_INITIALIZER {{}, {weights, {uint(0), uint(1088), uint(3200), uint(5312), uint(7424)}, {uint(1024), uint(3136), uint(5248), uint(7360), uint(7936)}, {0.01}, {}}}
#define VECTOR_FORMAT half
