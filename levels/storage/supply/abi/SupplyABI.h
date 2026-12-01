#pragma once

#include <cstdint>
#include <string_view>

namespace tilelang_weft::abi::supply {

enum class ResidencyMode : uint8_t {
  StreamingDirect = 0,
  HoistActQ8 = 1,
  PackedL1Panel = 2,
  PackedL2Panel = 3,
};

// Pending decision carrier attributes (consumed at Materialize)
inline constexpr std::string_view kPendingPanelResidencyAttr =
    "tl_supply.pending_panel_residency";
inline constexpr std::string_view kPendingSoftwarePipelineAttr =
    "tl_supply.pending_software_pipeline";
inline constexpr std::string_view kPendingVectorScheduleAttr =
    "tl_supply.pending_vector_schedule";

// Materialized attributes
inline constexpr std::string_view kResidencyAttr = "tl_supply.panel_residency";
inline constexpr std::string_view kPipelineStagesAttr =
    "tl_supply.software_pipeline";
inline constexpr std::string_view kVectorScheduleAttr =
    "tl_supply.vector_schedule";
inline constexpr std::string_view kArenaBytesAttr = "supply.arena_bytes";

} // namespace tilelang_weft::abi::supply
