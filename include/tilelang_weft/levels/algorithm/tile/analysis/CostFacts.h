#pragma once

#include "compilerinfra/Cost.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace tilelang_weft::abi::tile {

inline std::optional<double> requireFact(compilerinfra::CostContext &ctx,
                                         llvm::StringRef key,
                                         llvm::StringRef unit) {
  if (const compilerinfra::MachineFact *q = ctx.fact(key, unit)) {
    if (auto num = q->value.getAsNumber())
      return *num;
    if (auto iv = q->value.getAsInteger())
      return static_cast<double>(*iv);
  }
  return std::nullopt;
}

struct EncodedSchemaFacts {
  int64_t blockElements = 0;
  int64_t groupK = 32;
  int64_t weightBits = 0;
  int64_t maxAbsWeight = 127;
  double rawBytesPerElem = 4.0;
  double unpackedBytesPerElem = 4.0;
  double unpackOpsPerElem = 0.0;
  int64_t lutEntries = 0;
  int64_t lutPackedPerWord = 1;
  bool isQuantized = false;
};

// Pure structural schema-level traits derived from declared encoding record
// bitwidths/elements (used as fallback when EncodingDeclOp storage_bits is
// queried). Never branches on workload names or problem shapes.
inline EncodedSchemaFacts classifyRecordSchema(int64_t elements,
                                               int64_t storageBits,
                                               int64_t maxFieldBits,
                                               int64_t lutTableElems,
                                               int64_t lutPackedWidth) {
  EncodedSchemaFacts f;
  if (elements <= 0 || storageBits <= 0)
    return f;
  f.isQuantized = true;
  f.blockElements = elements;
  f.rawBytesPerElem = static_cast<double>(storageBits) / (8.0 * elements);
  f.unpackedBytesPerElem = 1.0;

  double avgBits = static_cast<double>(storageBits) / static_cast<double>(elements);
  if (maxFieldBits > 0 && maxFieldBits <= 8) {
    f.weightBits = maxFieldBits;
  } else if (avgBits < 2.2) {
    f.weightBits = 2;
  } else if (avgBits < 3.8) {
    f.weightBits = 3;
  } else if (avgBits < 5.0) {
    f.weightBits = 4;
  } else if (avgBits < 6.0) {
    f.weightBits = 5;
  } else if (avgBits < 7.2) {
    f.weightBits = 6;
  } else {
    f.weightBits = 8;
  }

  f.groupK = elements >= 256 ? 32 : std::max<int64_t>(16, elements);
  if (f.weightBits <= 2) {
    f.maxAbsWeight = 3;
    f.groupK = 16;
    f.unpackOpsPerElem = 4.0;
  } else if (f.weightBits == 3) {
    f.maxAbsWeight = 7;
    f.groupK = 16;
    f.unpackOpsPerElem = 4.5;
  } else if (f.weightBits == 4) {
    f.maxAbsWeight = 15;
    f.unpackOpsPerElem = 3.0;
  } else if (f.weightBits == 5) {
    f.maxAbsWeight = 31;
    f.unpackOpsPerElem = 3.5;
  } else if (f.weightBits == 6) {
    f.maxAbsWeight = 63;
    f.groupK = 16;
    f.unpackOpsPerElem = 3.5;
  } else {
    f.maxAbsWeight = 127;
    f.unpackOpsPerElem = 1.0;
  }

  if (lutTableElems > 0) {
    f.lutEntries = lutTableElems;
    f.lutPackedPerWord = std::max<int64_t>(1, lutPackedWidth);
  }
  return f;
}

} // namespace tilelang_weft::abi::tile
