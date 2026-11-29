#pragma once

#include <cstdint>
#include <string_view>

namespace tilelang_weft::abi::tile {

inline constexpr std::string_view kProgramSymbolAttr = "sym_name";
inline constexpr std::string_view kAbiJsonAttr = "abi_json";
inline constexpr std::string_view kGridJsonAttr = "grid_json";
inline constexpr std::string_view kCpuThreadsAttr = "cpu_num_threads";
inline constexpr std::string_view kDenormalSemanticAttr = "tl.denormal";
inline constexpr std::string_view kFpContractSemanticAttr = "tl.fp_contract";
inline constexpr std::string_view kFastMathSemanticAttr = "tl.fast_math";
inline constexpr std::string_view kMatrixSemanticAttr = "tl.matrix_arithmetic";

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
