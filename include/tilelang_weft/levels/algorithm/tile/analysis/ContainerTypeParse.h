#pragma once

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <optional>

namespace tilelang_weft::abi::tile {

// Parse the shape bracket `[d0, d1, ...]` from a formatted `!weft_kernel.view<..., [shape], [axes]>`
// or `!weft_kernel.slice<..., [shape], [axes]>` string.
inline bool parseWeftContainerShape(llvm::StringRef tyStr,
                                    llvm::SmallVectorImpl<int64_t> &shapeOut) {
  shapeOut.clear();
  size_t encEnd = tyStr.find(">, [");
  if (encEnd == llvm::StringRef::npos)
    return false;
  size_t start = encEnd + 4;
  size_t close = tyStr.find(']', start);
  if (close == llvm::StringRef::npos)
    return false;
  llvm::StringRef body = tyStr.slice(start, close).trim();
  if (body.empty())
    return true;
  llvm::SmallVector<llvm::StringRef, 4> parts;
  body.split(parts, ',');
  for (llvm::StringRef p : parts) {
    llvm::StringRef tok = p.trim();
    if (tok == "?" || tok == "-1") {
      shapeOut.push_back(-1);
      continue;
    }
    int64_t val = 0;
    if (tok.getAsInteger(10, val))
      return false;
    shapeOut.push_back(val);
  }
  return true;
}

inline bool computeRowMajorStrides(llvm::ArrayRef<int64_t> shape,
                                   llvm::SmallVectorImpl<int64_t> &stridesOut,
                                   int64_t kDynSentinel) {
  stridesOut.assign(shape.size(), kDynSentinel);
  if (shape.empty())
    return true;
  int64_t running = 1;
  bool known = true;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    stridesOut[i] = known ? running : kDynSentinel;
    if (shape[i] <= 0) {
      known = false;
    } else if (known) {
      running *= shape[i];
    }
  }
  return true;
}

inline std::optional<std::pair<int64_t, int64_t>>
parseWeftElementIntRange(llvm::StringRef outTypeStr) {
  // Match scalar or `!weft_kernel.value<ui4, ...>` / `!weft_kernel.value<si8, ...>`
  llvm::StringRef elem = outTypeStr.trim();
  if (elem.starts_with("!weft_kernel.value<")) {
    elem = elem.drop_front(llvm::StringRef("!weft_kernel.value<").size());
    size_t comma = elem.find(',');
    if (comma != llvm::StringRef::npos)
      elem = elem.slice(0, comma).trim();
  }
  if (elem == "ui1" || elem == "u1" || elem == "i1")
    return std::make_pair<int64_t, int64_t>(0, 1);
  if (elem == "ui2" || elem == "u2")
    return std::make_pair<int64_t, int64_t>(0, 3);
  if (elem == "ui4" || elem == "u4")
    return std::make_pair<int64_t, int64_t>(0, 15);
  if (elem == "si4" || elem == "i4")
    return std::make_pair<int64_t, int64_t>(-8, 7);
  if (elem == "ui6" || elem == "u6")
    return std::make_pair<int64_t, int64_t>(0, 63);
  if (elem == "ui8" || elem == "u8")
    return std::make_pair<int64_t, int64_t>(0, 255);
  if (elem == "si8" || elem == "i8")
    return std::make_pair<int64_t, int64_t>(-128, 127);
  if (elem == "ui16" || elem == "u16")
    return std::make_pair<int64_t, int64_t>(0, 65535);
  if (elem == "si16" || elem == "i16")
    return std::make_pair<int64_t, int64_t>(-32768, 32767);
  return std::nullopt;
}

} // namespace tilelang_weft::abi::tile
