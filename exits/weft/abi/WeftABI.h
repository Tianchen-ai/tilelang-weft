#pragma once

#include <cstdint>
#include <string_view>

namespace tilelang_weft::abi::weft {

inline constexpr uint32_t kWeftPackageSchemaVersion = 1;
inline constexpr std::string_view kPackageAttr = "tl_weft.package";
inline constexpr std::string_view kHostEntrySymbol = "tilelang_host_entry";
inline constexpr std::string_view kHostErrorSymbol = "tilelang_last_error";

inline constexpr std::string_view kImplSimdFma = "exits/weft::weft-simd-fma";
inline constexpr std::string_view kImplRvvBf16Wma = "exits/weft::weft-rvv-bf16-wma";
inline constexpr std::string_view kImplIme1Dot = "exits/weft::weft-spacemit-ime1";
inline constexpr std::string_view kImplIme2Dot = "exits/weft::weft-spacemit-ime2";
inline constexpr std::string_view kImplBrgemmF32 = "exits/weft::onednn-brgemm-f32";

} // namespace tilelang_weft::abi::weft
