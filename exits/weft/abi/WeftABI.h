#pragma once

#include <cstdint>
#include <string_view>

namespace tilelang_weft::abi::weft {

inline constexpr uint32_t kWeftPackageSchemaVersion = 1;
inline constexpr std::string_view kPackageAttr = "tl_weft.package";
inline constexpr std::string_view kHostEntrySymbol = "tilelang_host_entry";
inline constexpr std::string_view kHostRowDispatchSymbol =
    "tilelang_row_dispatch";
inline constexpr std::string_view kHostErrorSymbol = "tilelang_last_error";

// TaskContractOp TypedContract implementation IDs
inline constexpr std::string_view kImplSimdFma = "exits/weft::weft-simd-fma";
inline constexpr std::string_view kImplRvvBf16Wma =
    "exits/weft::weft-rvv-bf16-wma";
inline constexpr std::string_view kImplIme1Dot =
    "exits/weft::weft-spacemit-ime1";
inline constexpr std::string_view kImplIme2Dot =
    "exits/weft::weft-spacemit-ime2";
inline constexpr std::string_view kImplAvxVnni =
    "exits/weft::weft-x86-avx-vnni";
inline constexpr std::string_view kImplBrgemmF32 =
    "exits/weft::onednn-brgemm-f32";

// TaskDotOp TypedContract implementation IDs
inline constexpr std::string_view kImplDotSimdFma =
    "exits/weft::weft-dot-simd-fma";
inline constexpr std::string_view kImplDotRvvBf16Wma =
    "exits/weft::weft-dot-rvv-bf16-wma";
inline constexpr std::string_view kImplDotIme1 =
    "exits/weft::weft-dot-spacemit-ime1";
inline constexpr std::string_view kImplDotIme2 =
    "exits/weft::weft-dot-spacemit-ime2";
inline constexpr std::string_view kImplDotAvxVnni =
    "exits/weft::weft-dot-x86-avx-vnni";

} // namespace tilelang_weft::abi::weft
