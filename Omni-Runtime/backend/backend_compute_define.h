#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include "Omni-Runtime/backend/backend_define.h"

namespace omni_runtime::backend {

struct AdaRmsNorm final {
  DeviceView input;
  DeviceView scale;
  DeviceView shift;
  int32_t rows;
  int32_t hidden_size;
  float epsilon;
  DeviceView output;
};

struct FlowStep final {
  DeviceView state;
  DeviceView velocity;
  float dt;
  uint64_t element_count;
  DeviceView output;
};

struct Relu2 final {
  DeviceView input;
  uint64_t element_count;
  DeviceView output;
};

struct GeGLU final {
  DeviceView gate;
  DeviceView up;
  uint64_t element_count;
  DeviceView output;
};

struct FourierActionEmbed final {
  DeviceView action;
  float timestep;
  int32_t num_waypoints;
  int32_t action_dim;
  int32_t num_fourier_feats;
  float max_freq;
  DeviceView output;
};

struct AntialiasPositionEmbedding final {
  DeviceView input;
  DeviceView position_weight;
  int32_t grid_height;
  int32_t grid_width;
  int32_t position_grid_size;
  int32_t hidden_size;
  int32_t merge_size;
  DeviceView output;
  int32_t batch_count = 1;
};

struct HwcPatchPreprocess final {
  DeviceView source;
  int32_t width_pixels;
  int32_t height_pixels;
  int32_t patch_size;
  int32_t merge_size;
  DeviceView destination;
  int32_t batch_count = 1;
};

struct GatedAdd final {
  DeviceView lhs;
  DeviceView rhs;
  DeviceView gate;
  uint64_t element_count;
  int32_t hidden_size;
  DeviceView output;
};

struct SplitGatedQuery final {
  DeviceView query_gate;
  int32_t token_count;
  int32_t head_count;
  int32_t head_size;
  DeviceView query;
  DeviceView gate;
};

struct FusedFfn final {
  DeviceView input;
  DeviceView fc1_weight;
  DeviceView fc1_bias;
  DeviceView fc2_weight;
  DeviceView fc2_bias;
  int32_t rows;
  int32_t input_size;
  int32_t intermediate_size;
  int32_t output_size;
  DeviceView output;
};

// Unlike Attention, the standalone MHA API stores [head, token, dimension].
struct MultiHeadAttention final {
  DeviceView query;
  DeviceView key;
  DeviceView value;
  int32_t heads;
  int32_t tokens;
  int32_t head_dim;
  bool is_causal;
  DeviceView output;
};

struct Linear final {
  DeviceView input;
  DeviceView weight;
  int32_t rows;
  int32_t inner;
  int32_t columns;
  DeviceView output;
  // Optional bias; add it before rounding the projection to its storage type.
  DeviceView bias;
  bool is_float_bias = true;
};

// A fork/join of two or three projections sharing the same input and shape.
struct ParallelLinear final {
  std::vector<Linear> projections;
};

bool ValidateParallelLinear(const ScalarType type, const BackendKind kind,
                            const ParallelLinear &operation);

struct Embedding final {
  DeviceView indices;
  DeviceView weight;
  int32_t token_count;
  int32_t hidden_size;
  DeviceView output;
};

// GGUF storage types are independent of the activation scalar type.
struct QuantizedLinear final {
  DeviceView input;
  DeviceView weight;
  int32_t weight_type;
  float weight_scale;
  int32_t rows;
  int32_t inner;
  int32_t columns;
  DeviceView output;
  DeviceView activation_scales;
  int32_t activation_block_size = 32;
  bool is_packed_nvfp4 = false;
  bool is_ggml_split_k = false;
  bool is_packed_q8 = false;
  bool is_soa_weight = false;
};

struct QuantizeActivation final {
  // NVFP4 prefill stores row-unscaled values or, with is_packed_nvfp4, GGUF
  // 36-byte blocks of 64 values. Both forms repeat the row scale per 16 values.
  DeviceView input;
  int32_t weight_type;
  int32_t rows;
  int32_t columns;
  bool is_decode;
  DeviceView output;
  DeviceView scales;
  bool is_ggml_rounding = false;
  bool is_packed_nvfp4 = false;
  // Store signed byte codes rather than codes expanded to the activation scalar type.
  bool is_packed_q8 = false;
};

struct QuantizedEmbedding final {
  DeviceView indices;
  DeviceView weight;
  int32_t weight_type;
  int32_t token_count;
  int32_t hidden_size;
  int32_t vocabulary_size;
  DeviceView output;
};

struct Fp8Linear final {
  DeviceView input;
  DeviceView weight;
  DeviceView weight_scales;
  int32_t rows;
  int32_t inner;
  int32_t columns;
  DeviceView output;
  int32_t block_reduction_groups = 1;
};

struct Fp8GemmLinear final {
  DeviceView input;
  DeviceView weight;
  DeviceView weight_scales;
  int32_t rows;
  int32_t inner;
  int32_t columns;
  DeviceView output;
};

struct Fp8ChannelLinear final {
  DeviceView input;
  DeviceView weight;
  DeviceView weight_scales;
  int32_t rows;
  int32_t inner;
  int32_t columns;
  DeviceView output;
};

struct CausalConv1d final {
  DeviceView input;
  DeviceView weight;
  DeviceView state;
  int32_t token_count;
  int32_t channels;
  int32_t kernel_size;
  DeviceView output;
};

struct GatedDeltaNet final {
  DeviceView qkv;
  DeviceView alpha;
  DeviceView beta;
  DeviceView decay_weight;
  DeviceView time_bias;
  DeviceView state;
  int32_t token_count;
  int32_t key_head_count;
  int32_t value_head_count;
  int32_t head_size;
  float epsilon;
  DeviceView output;
  bool is_chunked = false;
  bool is_log_decay = false;
};

struct SigmoidGate final {
  DeviceView input;
  DeviceView gate;
  uint64_t element_count;
  DeviceView output;
};

struct PartialMultiAxisRope final {
  DeviceView query;
  DeviceView key;
  DeviceView position_ids;
  int32_t tokens;
  int32_t query_heads;
  int32_t key_value_heads;
  int32_t head_dim;
  int32_t rotary_dim;
  int32_t temporal_section;
  int32_t height_section;
  int32_t width_section;
  float frequency_base;
  DeviceView query_output;
  DeviceView key_output;
};

struct RmsNorm final {
  DeviceView input;
  DeviceView weight;
  int32_t rows;
  int32_t hidden_size;
  float epsilon;
  DeviceView output;
  bool is_ggml_normalization = false;
  bool is_float_weight = false;
};

struct LayerNorm final {
  DeviceView input;
  DeviceView weight;
  DeviceView bias;
  int32_t rows;
  int32_t hidden_size;
  float epsilon;
  DeviceView output;
  bool is_ggml_normalization = false;
};

struct MultiAxisRope final {
  DeviceView query;
  DeviceView key;
  DeviceView position_ids;
  int32_t tokens;
  int32_t query_heads;
  int32_t key_value_heads;
  int32_t head_dim;
  int32_t temporal_section;
  int32_t height_section;
  int32_t width_section;
  float frequency_base;
  DeviceView query_output;
  DeviceView key_output;
};

struct StoreKvCache final {
  DeviceView key;
  DeviceView value;
  int32_t token_count;
  int32_t key_value_size;
  int32_t start_position;
  int32_t cache_capacity;
  DeviceView key_cache;
  DeviceView value_cache;
  DeviceView cache_position;
  bool is_fp16_cache = false;
  bool is_fp16_key_value = false;
};

struct Attention final {
  DeviceView query;
  DeviceView key_cache;
  DeviceView value_cache;
  int32_t query_token_count;
  int32_t query_head_count;
  int32_t key_value_head_count;
  int32_t cached_token_count;
  int32_t start_position;
  int32_t head_dim;
  bool is_causal;
  DeviceView output;
  DeviceView decode_partials;
  DeviceView cache_position;
  bool is_fp16_attention = false;
  bool is_fp16_accumulation = false;
  bool is_fp16_key_value = false;
  bool is_ggml_softmax = false;
  int32_t batch_count = 1;
};

struct AdvanceSequence final {
  DeviceView positions;
  DeviceView cache_position;
};

struct ResidualRmsNorm final {
  DeviceView input;
  DeviceView residual;
  DeviceView weight;
  int32_t rows;
  int32_t hidden_size;
  float epsilon;
  DeviceView residual_output;
  DeviceView output;
  bool is_ggml_normalization = false;
  bool is_float_weight = false;
};

struct NormalizeRopeCache final {
  DeviceView query;
  DeviceView key;
  DeviceView value;
  DeviceView query_weight;
  DeviceView key_weight;
  DeviceView positions;
  DeviceView cache_position;
  int32_t query_heads;
  int32_t key_value_heads;
  int32_t head_dim;
  int32_t cache_capacity;
  int32_t temporal_section;
  int32_t height_section;
  int32_t width_section;
  float frequency_base;
  float epsilon;
  DeviceView query_output;
  DeviceView key_cache;
  DeviceView value_cache;
};

struct Add final {
  DeviceView lhs;
  DeviceView rhs;
  uint64_t element_count;
  DeviceView output;
};

struct SwiGLU final {
  DeviceView gate;
  DeviceView up;
  uint64_t element_count;
  DeviceView output;
  bool is_ggml_silu = false;
  bool is_float_gate = false;
};

struct Argmax final {
  DeviceView logits;
  int32_t rows;
  int32_t columns;
  DeviceView output;
};

struct ImagePatchPreprocess final {
  uint64_t pixel_count;
  DeviceView source;
  int32_t source_width_pixels;
  int32_t source_height_pixels;
  int32_t patch_size;
  DeviceView destination;
  int32_t input_width_pixels = 0;
  int32_t input_height_pixels = 0;
  bool is_letterbox = false;
  bool is_pillow_resize = false;
};

struct PairedPatchEmbedding final {
  DeviceView input;
  DeviceView first_weight;
  DeviceView second_weight;
  DeviceView bias;
  int32_t height;
  int32_t width;
  int32_t channels;
  int32_t output_channels;
  int32_t spatial_patch;
  DeviceView output;
  bool is_fp16_projection = false;
};

struct GridPositionEmbedding final {
  DeviceView input;
  DeviceView position_weight;
  int32_t grid_height;
  int32_t grid_width;
  int32_t position_grid_size;
  int32_t hidden_size;
  int32_t merge_size;
  DeviceView output;
  bool is_ggml_interpolation = false;
};

struct Bias final {
  DeviceView input;
  DeviceView bias;
  uint64_t element_count;
  int32_t row_size;
  DeviceView output;
};

struct BiasResidual final {
  DeviceView input;
  DeviceView bias;
  DeviceView residual;
  uint64_t element_count;
  int32_t row_size;
  DeviceView output;
};

struct GeluBias final {
  DeviceView input;
  DeviceView bias;
  uint64_t element_count;
  int32_t row_size;
  bool is_approximate = true;
  DeviceView output;
  bool is_ggml_gelu = false;
};

struct GridQkvRope final {
  DeviceView qkv;
  int32_t token_count;
  int32_t grid_height;
  int32_t grid_width;
  int32_t merge_size;
  int32_t head_count;
  int32_t head_size;
  DeviceView query;
  DeviceView key;
  DeviceView value;
  bool is_fp16_key_value = false;
  bool is_ggml_rope = false;
};

struct PatchEmbedding final {
  DeviceView input;
  DeviceView weight;
  DeviceView bias;
  int32_t frames;
  int32_t height;
  int32_t width;
  int32_t channels;
  int32_t output_channels;
  int32_t temporal_patch;
  int32_t spatial_patch;
  DeviceView output;
};

struct PatchMerge final {
  DeviceView input;
  int32_t token_count;
  int32_t grid_width;
  int32_t hidden_size;
  int32_t merge_size;
  DeviceView output;
};

struct DSpineTapCopy final {
  DeviceView input;
  DeviceView output;
  int32_t token_count;
  int32_t hidden_size;
  int32_t tap_index;
  int32_t tap_count;
};

struct DSpineFillBlockIds final {
  DeviceView anchor_token;
  DeviceView output;
  int32_t block_size;
  int32_t mask_token_id;
};

struct DSpineContextRopeCache final {
  DeviceView key;
  DeviceView value;
  DeviceView key_weight;
  DeviceView ring_position;
  DeviceView key_cache;
  DeviceView value_cache;
  int32_t token_count;
  int32_t kv_heads;
  int32_t head_dim;
  int32_t sliding_window;
  float epsilon;
  float frequency_base;
};

struct DSpineDraftAttention final {
  DeviceView query;
  DeviceView key;
  DeviceView value;
  DeviceView query_weight;
  DeviceView key_weight;
  DeviceView key_cache;
  DeviceView value_cache;
  DeviceView ring_position;
  DeviceView output;
  int32_t block_size;
  int32_t query_heads;
  int32_t kv_heads;
  int32_t head_dim;
  int32_t sliding_window;
  float epsilon;
  float frequency_base;
};

struct DSpineBridgeNorm final {
  DeviceView input;
  DeviceView output;
  DeviceView rms_output;
  int32_t rows;
  int32_t width;
  float epsilon;
  bool is_code_scale = false;
};

struct DSpineBridgeGate final {
  DeviceView packed;
  DeviceView tsv;
  DeviceView anchor_token;
  DeviceView gate_bias;
  DeviceView output;
  int32_t block_size;
  int32_t rank;
  int32_t vocab_size;
};

struct DSpineBridgeResidualNorm final {
  DeviceView raw;
  DeviceView rms;
  DeviceView delta;
  DeviceView norm_weight;
  DeviceView output;
  DeviceView residual_output;
  DeviceView denom_output;
  int32_t block_size;
  int32_t hidden_size;
  float epsilon;
};

struct DSpineTopkRefine final {
  DeviceView logits;
  DeviceView anchor_token;
  DeviceView rms;
  DeviceView denom;
  DeviceView packed;
  DeviceView last_msg;
  DeviceView tsv;
  DeviceView tg;
  DeviceView gate_bias;
  DeviceView chunk_max_scratch;
  DeviceView cand_ids_scratch;
  DeviceView cand_vals_scratch;
  DeviceView output;
  int32_t block_size;
  int32_t vocab_size;
  int32_t rank;
};

struct DSpineBuildTg final {
  DeviceView head_weight;
  DeviceView norm_weight;
  DeviceView write_weight;
  DeviceView output;
  int32_t vocab_size;
  int32_t hidden_size;
  int32_t rank;
  int32_t head_weight_type;
  bool is_soa_head = false;
};

struct HyperConnectionExpand final {
  DeviceView input;
  int32_t token_count;
  int32_t hc_count;
  int32_t hidden_size;
  DeviceView output;
};

struct GroupedRmsNorm final {
  DeviceView input;
  DeviceView weight;
  int32_t rows;
  int32_t groups;
  int32_t group_size;
  float epsilon;
  DeviceView output;
};

struct HyperConnectionSiluScale final {
  DeviceView input;
  uint64_t element_count;
  float scale_factor;
  DeviceView output;
};

struct HyperConnectionMixReduce final {
  DeviceView normed;
  DeviceView weights;
  int32_t token_count;
  int32_t hc_count;
  int32_t hidden_size;
  DeviceView output;
};

struct HyperConnectionCombine final {
  DeviceView residual;
  DeviceView block_output;
  DeviceView inject;
  int32_t token_count;
  int32_t hc_count;
  int32_t hidden_size;
  DeviceView output;
};

struct PleNgramLookup final {
  DeviceView token_ids;
  DeviceView history;
  DeviceView multipliers;
  DeviceView offsets;
  DeviceView vocab_sizes;
  DeviceView table;
  DeviceView weight_scale;
  int32_t token_count;
  int32_t ngram_size;
  int32_t heads_per_ngram;
  int32_t head_dim;
  int32_t eos_token_id;
  uint64_t vocab_rows;
  DeviceView output;
};

struct PleGateValue final {
  DeviceView key;
  DeviceView query;
  DeviceView value;
  int32_t token_count;
  int32_t hc_count;
  int32_t hidden_size;
  DeviceView output;
};

struct DilatedCausalConv1dAdd final {
  DeviceView input;
  DeviceView residual;
  DeviceView weight;
  DeviceView state;
  int32_t token_count;
  int32_t channels;
  int32_t kernel_size;
  int32_t dilation;
  DeviceView hidden_state;
};

struct MoeTopkRouter final {
  DeviceView logits;
  int32_t token_count;
  int32_t expert_count;
  int32_t top_k;
  bool is_renormalize = true;
  DeviceView expert_ids;
  DeviceView expert_weights;
};

struct MoeNvfp4Ffn final {
  DeviceView input;
  DeviceView expert_ids;
  DeviceView expert_weights;
  DeviceView gate_weight;
  DeviceView gate_scales;
  DeviceView up_weight;
  DeviceView up_scales;
  DeviceView down_weight;
  DeviceView down_scales;
  DeviceView intermediate;
  int32_t token_count;
  int32_t expert_count;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  DeviceView output;
};

struct MoeFp8Ffn final {
  DeviceView input;
  DeviceView expert_ids;
  DeviceView expert_weights;
  DeviceView gate_weight;
  DeviceView gate_scales;
  DeviceView up_weight;
  DeviceView up_scales;
  DeviceView down_weight;
  DeviceView down_scales;
  DeviceView intermediate;
  int32_t token_count;
  int32_t expert_count;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  DeviceView output;
};

struct SharedExpertGateAdd final {
  DeviceView routed_output;
  DeviceView shared_output;
  DeviceView gate_logit;
  int32_t token_count;
  int32_t hidden_size;
  DeviceView output;
};

struct QsaIndexCompress final {
  DeviceView index_qk;
  DeviceView position_ids;
  DeviceView q_norm_weight;
  DeviceView k_norm_weight;
  DeviceView pending_keys;
  DeviceView pending_positions;
  DeviceView compressed_k_cache;
  DeviceView cache_position;
  int32_t token_count;
  int32_t start_position;
  int32_t index_n_heads;
  int32_t index_head_dim;
  int32_t compress_ratio;
  int32_t rotary_dim;
  int32_t temporal_section;
  int32_t height_section;
  int32_t width_section;
  float frequency_base;
  float epsilon;
  int32_t cache_capacity;
  DeviceView index_q_output;
};

struct QsaSparseAttention final {
  DeviceView query;
  DeviceView index_q;
  DeviceView key_cache;
  DeviceView value_cache;
  DeviceView compressed_k_cache;
  DeviceView cache_position;
  DeviceView decode_partials;
  int32_t query_token_count;
  int32_t query_head_count;
  int32_t key_value_head_count;
  int32_t cached_token_count;
  int32_t start_position;
  int32_t head_dim;
  int32_t index_n_heads;
  int32_t index_head_dim;
  int32_t indexer_budget;
  int32_t compress_ratio;
  DeviceView output;
};

struct DFlashGroupedConv final {
  DeviceView input;
  DeviceView coeff;
  DeviceView base_kernel;
  int32_t block_size;
  int32_t hidden_size;
  int32_t group_size;
  int32_t taps;
  int32_t side;
  DeviceView output;
};

struct DFlash2CandidateSelect final {
  DeviceView logits;
  DeviceView hidden_proj;
  DeviceView pred_codebook;
  DeviceView succ_codebook;
  DeviceView anchor_token;
  DeviceView chunk_max_scratch;
  DeviceView cand_ids_scratch;
  DeviceView cand_vals_scratch;
  DeviceView output;
  int32_t block_size;
  int32_t vocab_size;
  int32_t rank;
};

struct BatchedPrefixAttention final {
  DeviceView query;
  DeviceView key;
  DeviceView value;
  DeviceView prefix_key_cache;
  DeviceView prefix_value_cache;
  DeviceView suffix_key_cache;
  DeviceView suffix_value_cache;
  DeviceView prefix_length_position;
  DeviceView suffix_step;
  int32_t batch_count;
  int32_t max_prefix_tokens;
  int32_t max_suffix_tokens;
  int32_t query_head_count;
  int32_t key_value_head_count;
  int32_t head_dim;
  DeviceView output;
};

struct MaskedTopPSample final {
  DeviceView logits;
  int32_t rows;
  int32_t columns;
  int32_t masked_eos_id;
  int32_t mask_start_0;
  int32_t mask_end_0;
  int32_t mask_start_1;
  int32_t mask_end_1;
  DeviceView sampling_params;
  DeviceView seed_buffer;
  DeviceView suffix_step;
  DeviceView positions;
  DeviceView output;
  int32_t top_k = 0;
  float presence_penalty = 0.0F;
  DeviceView present_tokens = {};
  DeviceView draft_tokens = {};
};

using ComputeOperation =
    std::variant<Embedding, RmsNorm, LayerNorm, MultiAxisRope, StoreKvCache, Attention, Add, SwiGLU,
                 GeGLU, Argmax, ImagePatchPreprocess, PairedPatchEmbedding, GridPositionEmbedding,
                 Bias,
                 BiasResidual, GeluBias, GridQkvRope, Linear, AdvanceSequence, ResidualRmsNorm,
                 NormalizeRopeCache, AdaRmsNorm, FlowStep, GatedAdd, SplitGatedQuery, FusedFfn,
                 MultiHeadAttention, PatchEmbedding, PatchMerge, ParallelLinear, QuantizedLinear,
                 QuantizedEmbedding, CausalConv1d, GatedDeltaNet, SigmoidGate, PartialMultiAxisRope,
                 QuantizeActivation, Fp8Linear, Fp8GemmLinear, Fp8ChannelLinear, DSpineTapCopy,
                 DSpineFillBlockIds,
                 DSpineContextRopeCache, DSpineDraftAttention, DSpineBridgeNorm, DSpineBridgeGate,
                 DSpineBridgeResidualNorm, DSpineTopkRefine, DSpineBuildTg, HyperConnectionExpand,
                 GroupedRmsNorm, HyperConnectionSiluScale, HyperConnectionMixReduce,
                 HyperConnectionCombine, PleNgramLookup, PleGateValue, DilatedCausalConv1dAdd,
                 MoeTopkRouter, MoeNvfp4Ffn, MoeFp8Ffn, SharedExpertGateAdd, QsaIndexCompress,
                 QsaSparseAttention, DFlashGroupedConv, DFlash2CandidateSelect, Relu2,
                 FourierActionEmbed, AntialiasPositionEmbedding, HwcPatchPreprocess,
                 BatchedPrefixAttention, MaskedTopPSample>;

struct ComputeNode final {
  ComputeOperation operation;
  std::vector<uint32_t> dependencies;
};

} // namespace omni_runtime::backend
