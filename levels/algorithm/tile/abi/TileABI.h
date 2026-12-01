#pragma once

#include <cstdint>
#include <string_view>

namespace tilelang_weft::abi::tile {

inline constexpr std::string_view kProgramSymbolAttr = "sym_name";
inline constexpr std::string_view kAbiJsonAttr = "abi_json";
inline constexpr std::string_view kGridJsonAttr = "grid_json";
inline constexpr std::string_view kCpuThreadsAttr = "cpu_num_threads";

// Standard floating-point semantic references (op FastMathFlags + fn DenormalMode)
inline constexpr std::string_view kDenormalSemanticAttr = "tl.denormal";
inline constexpr std::string_view kFpContractSemanticAttr = "tl.fp_contract";
inline constexpr std::string_view kFastMathSemanticAttr = "tl.fast_math";

// Narrow / quantized / matrix semantic references (strictly separate from FP)
inline constexpr std::string_view kMatrixSemanticAttr = "tl.matrix_arithmetic";
inline constexpr std::string_view kGgmlQ8QuantSemanticAttr = "tl.ggml_q8_quant";
inline constexpr std::string_view kNarrowIntAccSemanticAttr = "tl.narrow_int_acc";
inline constexpr std::string_view kImeLaneSemanticAttr = "tl.ime_lane_contract";

// Optional explicit author tile/grain hints preserved by DecisionPass
inline constexpr std::string_view kAuthorGrainAttr = "tl.author_grain";
inline constexpr std::string_view kAuthorTileBlockingAttr = "tl.author_tile_blocking";
inline constexpr std::string_view kBarrierSplitAttr = "tl.barrier_split";

inline constexpr bool isPrimitiveWeftUnary(std::string_view kind) {
  return kind == "neg" || kind == "abs" || kind == "exp" || kind == "exp2" ||
         kind == "sqrt" || kind == "rsqrt" || kind == "log" || kind == "floor";
}

inline constexpr bool isSupportedImportedUnary(std::string_view kind) {
  return isPrimitiveWeftUnary(kind) || kind == "ceil" || kind == "relu" ||
         kind == "sigmoid" || kind == "silu" || kind == "softplus" ||
         kind == "tanh" || kind == "log2";
}

} // namespace tilelang_weft::abi::tile
