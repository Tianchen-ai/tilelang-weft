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
  bool hasAmx = false;
};

inline constexpr std::string_view kWorkGrainAttr = "cpu.grain";
inline constexpr std::string_view kContractionEngineAttr = "cpu.engine";
inline constexpr std::string_view kTuningRowsJsonAttr = "cpu.rows_json";

} // namespace tilelang_weft::abi::cpu
