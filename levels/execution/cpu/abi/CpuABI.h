#pragma once

#include <cstdint>
#include <string_view>

namespace tilelang_weft::abi::cpu {

struct CpuCohortDescriptor {
  int64_t vectorBits = 128;
  int64_t vectorRegisters = 32;
  int64_t maxLmulEighths = 64;
  int64_t l1CacheBytes = 32768;
  int64_t l2CacheBytes = 524288;
  int64_t privateStackBytes = 65536;
  int64_t workers = 1;
  bool isRiscv = false;
  bool hasZvfbfmin = false;
  bool hasZvfbfwma = false;
  bool hasIme1 = false;
  bool hasIme2 = false;
  bool hasAvx512 = false;
  bool hasAvxVnni = false;
  bool hasAmx = false;
};

// Standardized target feature flags across Exit.cpp, Contracts.cpp, and decisions
inline constexpr std::string_view kFeatIme1 = "spacemit-ime1";
inline constexpr std::string_view kFeatIme2 = "spacemit-ime2";
inline constexpr std::string_view kFeatZvfbfmin = "zvfbfmin";
inline constexpr std::string_view kFeatZvfbfwma = "zvfbfwma";
inline constexpr std::string_view kFeatAvxVnni = "avx_vnni";
inline constexpr std::string_view kFeatBrgemmF32 = "weft_brgemm_f32";
inline constexpr std::string_view kFeatAmxInt8 = "amx_int8";

// Pending decision carrier attributes (consumed at Materialize)
inline constexpr std::string_view kPendingWorkPartitionAttr =
    "tl_cpu.pending_work_partition";
inline constexpr std::string_view kPendingTileBlockingAttr =
    "tl_cpu.pending_tile_blocking";
inline constexpr std::string_view kPendingContractionEngineAttr =
    "tl_cpu.pending_contraction_engine";

// Materialized attributes consumed by downstream nodes / exits
inline constexpr std::string_view kWorkPartitionAttr = "tl_cpu.work_partition";
inline constexpr std::string_view kTileBlockingAttr = "tl_cpu.tile_blocking";
inline constexpr std::string_view kContractionEngineAttr =
    "tl_cpu.contraction_engine";
inline constexpr std::string_view kContractionImplAttr =
    "tl_cpu.contraction_impl";

} // namespace tilelang_weft::abi::cpu
