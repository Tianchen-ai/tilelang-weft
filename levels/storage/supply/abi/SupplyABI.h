#pragma once

#include <cstdint>
#include <string_view>

namespace tilelang_weft::abi::supply {

enum class ResidencyMode : uint8_t {
  StreamingDirect = 0,
  HoistedPreparation = 1,
  PackedPanel = 2,
};

inline constexpr std::string_view kResidencyAttr = "supply.residency";
inline constexpr std::string_view kPipelineStagesAttr = "supply.pipeline_stages";
inline constexpr std::string_view kArenaBytesAttr = "supply.arena_bytes";

} // namespace tilelang_weft::abi::supply
