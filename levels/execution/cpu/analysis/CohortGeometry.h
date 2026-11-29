#pragma once

#include "compilerinfra/Proofs.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/JSON.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/ContainerTypeParse.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/CostFacts.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace tilelang_weft::cpu {

struct CohortWorkloadGeometry {
  int64_t totalJobs = 1;
  int64_t m = 1;
  int64_t n = 256;
  int64_t k = 1;
  int64_t bm = 1;
  int64_t bn = 64;
  int64_t bk = 64;
  double bytesA = 4.0;
  double bytesB = 4.0;
  double bytesC = 4.0;
  double fmaOpsPerItem = 64.0;
  double aluOpsPerItem = 16.0;
  double sharedBytesPerItem = 512.0;
  double privateBytesPerItem = 64.0;
  int64_t groupK = 32;
  int64_t weightBits = 0;
  int64_t maxAbsWeight = 127;
  bool hasContraction = false;
  bool isQuantized = false;
};

inline int64_t scalarTypeBytes(mlir::Type ty) {
  if (auto st = llvm::dyn_cast<mlir::ShapedType>(ty))
    ty = st.getElementType();
  if (!ty || !ty.isIntOrFloat())
    return 4;
  unsigned bits = ty.getIntOrFloatBitWidth();
  return std::max<int64_t>(1, (bits + 7) / 8);
}

inline tilelang_weft::abi::tile::EncodedSchemaFacts
extractProgramSchemaFacts(mlir::Operation *scopeOp) {
  namespace tl = tilelang_weft::tile;
  namespace tab = tilelang_weft::abi::tile;
  int64_t elems = 0, storageBits = 0, maxFieldBits = 0;
  int64_t lutElems = 0, lutPackedWidth = 1;

  scopeOp->walk([&](tl::EncodingDeclOp ed) {
    int64_t e = ed.getElements();
    int64_t sb = ed.getStorageBits();
    if (e >= 2 && e <= 8 && sb == e * 8) {
      lutPackedWidth = std::max<int64_t>(lutPackedWidth, e);
      return;
    }
    // Skip Q8_0 / Q8_1 / Q8_K activation partner schemas when a narrower weight
    // schema is also declared in the module.
    bool looksQ8Partner =
        (e == 32 && (sb == 272 || sb == 288)) || (e == 256 && sb == 2336);
    if (elems == 0 || !looksQ8Partner) {
      elems = e;
      storageBits = sb;
      maxFieldBits = 0;
      for (mlir::Attribute ftAttr : ed.getFieldTypes()) {
        llvm::StringRef ft = llvm::cast<mlir::StringAttr>(ftAttr).getValue();
        if (ft == "u1" || ft == "ui1")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 1);
        else if (ft == "u2" || ft == "ui2")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 2);
        else if (ft == "u4" || ft == "ui4" || ft == "i4" || ft == "si4")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 4);
        else if (ft == "u6" || ft == "ui6")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 6);
        else if (ft == "i8" || ft == "si8" || ft == "u8" || ft == "ui8")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 8);
      }
    }
  });

  scopeOp->walk([&](tl::LookupOp lkp) {
    if (auto st = llvm::dyn_cast<mlir::ShapedType>(lkp.getTable().getType())) {
      if (st.hasStaticShape())
        lutElems = std::max<int64_t>(lutElems, st.getNumElements());
    }
  });

  return tab::classifyRecordSchema(elems, storageBits, maxFieldBits, lutElems,
                                   lutPackedWidth);
}

inline CohortWorkloadGeometry analyzeCohortGeometry(mlir::Operation *rootOp) {
  namespace tl = tilelang_weft::tile;
  namespace tab = tilelang_weft::abi::tile;
  CohortWorkloadGeometry g;
  if (!rootOp)
    return g;

  mlir::Operation *scope = rootOp;
  while (scope->getParentOp() &&
         !llvm::isa<CohortOp, tl::ProgramOp, mlir::ModuleOp>(scope)) {
    scope = scope->getParentOp();
  }

  // 1. Parse grid jobs if CohortOp or ProgramOp
  if (auto gridAttr = scope->getAttrOfType<mlir::StringAttr>("grid_json")) {
    if (auto parsed = llvm::json::parse(gridAttr.getValue())) {
      if (const auto *arr = parsed->getAsArray()) {
        int64_t prod = 1;
        for (const auto &item : *arr) {
          if (auto iv = item.getAsInteger(); iv && *iv > 0)
            prod *= *iv;
          else
            prod *= 16; // dynamic grid axis conservative estimate
        }
        g.totalJobs = std::max<int64_t>(1, prod);
      }
    }
  }

  auto schema = extractProgramSchemaFacts(scope);
  g.isQuantized = schema.isQuantized;
  if (schema.isQuantized) {
    g.groupK = schema.groupK;
    g.weightBits = schema.weightBits;
    g.maxAbsWeight = schema.maxAbsWeight;
    g.bytesB = schema.rawBytesPerElem;
  }

  // 2. Inspect ViewDeclOps for outer M, N, K dimensions
  llvm::SmallVector<llvm::SmallVector<int64_t, 4>, 4> viewShapes;
  double maxElemBytes = 1.0;
  scope->walk([&](tl::ViewDeclOp vd) {
    llvm::SmallVector<int64_t, 4> dims(vd.getShape().begin(),
                                       vd.getShape().end());
    for (int64_t &d : dims)
      if (d <= 0)
        d = 1024;
    if (!dims.empty())
      viewShapes.push_back(dims);
    if (vd.getElemDtype() == "f64" || vd.getElemDtype() == "i64")
      maxElemBytes = std::max(maxElemBytes, 8.0);
    else if (vd.getElemDtype() == "f32" || vd.getElemDtype() == "i32")
      maxElemBytes = std::max(maxElemBytes, 4.0);
    else if (vd.getElemDtype() == "f16" || vd.getElemDtype() == "bf16" ||
             vd.getElemDtype() == "i16")
      maxElemBytes = std::max(maxElemBytes, 2.0);
  });

  // 3. Inspect Contractions (ContractOp, DotOp, MacGroupsOp, GemmOp)
  scope->walk([&](mlir::Operation *inner) {
    if (llvm::isa<ContractOp, DotOp, tl::GemmOp, tl::DotOp, tl::MacGroupsOp>(
            inner)) {
      g.hasContraction = true;
      auto lhsSt =
          llvm::dyn_cast<mlir::ShapedType>(inner->getOperand(0).getType());
      auto rhsSt =
          llvm::dyn_cast<mlir::ShapedType>(inner->getOperand(1).getType());
      auto resSt = inner->getNumResults() > 0
                       ? llvm::dyn_cast<mlir::ShapedType>(
                             inner->getResult(0).getType())
                       : mlir::ShapedType{};
      if (lhsSt && lhsSt.hasRank()) {
        g.bytesA = static_cast<double>(scalarTypeBytes(lhsSt));
        if (lhsSt.getRank() >= 2) {
          g.bm = std::max<int64_t>(1, lhsSt.getDimSize(0));
          g.bk = std::max<int64_t>(1, lhsSt.getDimSize(1));
        } else if (lhsSt.getRank() == 1) {
          g.bk = std::max<int64_t>(g.bk, lhsSt.getDimSize(0));
        }
      }
      if (rhsSt && rhsSt.hasRank() && !g.isQuantized) {
        g.bytesB = static_cast<double>(scalarTypeBytes(rhsSt));
      }
      if (resSt && resSt.hasRank()) {
        g.bytesC = static_cast<double>(scalarTypeBytes(resSt));
        if (resSt.getRank() >= 2) {
          g.bm = std::max<int64_t>(1, resSt.getDimSize(0));
          g.bn = std::max<int64_t>(1, resSt.getDimSize(1));
        }
      }
      if (auto mg = llvm::dyn_cast<tl::MacGroupsOp>(inner)) {
        g.groupK = std::max<int64_t>(1, mg.getGroup());
      }
    }
  });

  // Override (BM, BN, BK) if a tile-blocking decision was already materialized
  if (auto tbAttr = scope->getAttrOfType<mlir::DenseI64ArrayAttr>(
          tilelang_weft::abi::cpu::kTileBlockingAttr)) {
    if (tbAttr.size() == 3) {
      g.bm = std::max<int64_t>(1, tbAttr[0]);
      g.bn = std::max<int64_t>(1, tbAttr[1]);
      g.bk = std::max<int64_t>(1, tbAttr[2]);
    }
  }

  // Infer problem (M, N, K) from views
  if (g.hasContraction && viewShapes.size() >= 2) {
    // Distinguish 2D (M, K) x (N, K)/(K, N) -> (M, N) from 1D vec_dot (M, K) x (K,) -> (M,)
    int64_t maxRank = 1;
    for (const auto &vs : viewShapes)
      maxRank = std::max<int64_t>(maxRank, vs.size());
    if (maxRank >= 2) {
      // Output view is typically last 2D view or 1D (M,)
      const auto &first = viewShapes.front();
      const auto &last = viewShapes.back();
      if (last.size() == 1 && first.size() == 2) {
        g.m = 1;
        g.n = first[0];
        g.k = first[1];
      } else if (last.size() >= 2 && first.size() >= 2) {
        g.m = last[last.size() - 2];
        g.n = last[last.size() - 1];
        g.k = first.back();
      }
    } else if (!viewShapes.empty()) {
      g.m = 1;
      g.n = 1;
      g.k = viewShapes.front().back();
    }
  } else if (!viewShapes.empty()) {
    int64_t elems = 1;
    for (int64_t d : viewShapes.back())
      elems *= std::max<int64_t>(1, d);
    g.m = viewShapes.back().size() >= 2 ? viewShapes.back()[0] : 1;
    g.n = viewShapes.back().back();
    g.k = 1;
    g.bytesA = maxElemBytes;
    g.bytesC = maxElemBytes;
    int64_t perJob = std::max<int64_t>(1, elems / std::max<int64_t>(1, g.totalJobs));
    g.fmaOpsPerItem = static_cast<double>(perJob * 4);
    g.aluOpsPerItem = static_cast<double>(perJob * 2);
    g.sharedBytesPerItem = static_cast<double>(perJob) * (g.bytesA + g.bytesC);
    g.privateBytesPerItem = static_cast<double>(perJob) * g.bytesA;
  }

  // If whole-workload T.level.rows / T.level.cols is used inside a grid=1 Cohort,
  // expose the level domain trip count as effective parallel work items!
  if (g.totalJobs == 1) {
    int64_t levelItems = 1;
    scope->walk([&](tl::DomainOp dom) {
      int64_t ext = 0, part = 0;
      if (auto ce = dom.getExtent().getDefiningOp<tl::ConstOp>())
        (void)ce.getLit().trim().getAsInteger(10, ext);
      if (auto cp = dom.getPart().getDefiningOp<tl::ConstOp>())
        (void)cp.getLit().trim().getAsInteger(10, part);
      if (ext > 0 && part > 0 && dom.getDomainType().contains("\"m\""))
        levelItems = std::max<int64_t>(levelItems, (ext + part - 1) / part);
      else if (ext > 0 && part > 0 && dom.getDomainType().contains("\"n\""))
        levelItems = std::max<int64_t>(levelItems, (ext + part - 1) / part);
    });
    if (levelItems > 1)
      g.totalJobs = levelItems;
  }

  if (g.hasContraction) {
    double totalOps = 2.0 * g.m * g.n * g.k;
    double items = static_cast<double>(std::max<int64_t>(1, g.totalJobs));
    g.fmaOpsPerItem = totalOps / items;
    g.aluOpsPerItem =
        (g.isQuantized ? (schema.unpackOpsPerElem * g.n * g.k) : (0.25 * totalOps)) /
        items;
    double totalSharedBytes =
        g.m * g.k * g.bytesA + g.n * g.k * g.bytesB + g.m * g.n * g.bytesC;
    g.sharedBytesPerItem = totalSharedBytes / items;
    g.privateBytesPerItem =
        (g.bm * g.bk * g.bytesA + g.bk * g.bn * g.bytesB) /
        std::max(1.0, static_cast<double>(g.k) / std::max<int64_t>(1, g.bk));
  }

  return g;
}

// Prove via IntegerRangeContext whether `groupK` products `lhs * rhs` fit
// strictly inside signed i16 `[-32768, 32767]` without overflow.
inline bool proveNarrowI16SubblockSafe(mlir::Operation *op, int64_t groupK,
                                       int64_t fallbackWeightBits) {
  if (!op || groupK <= 0)
    return false;
  mlir::Operation *scope = op;
  while (scope->getParentOp() &&
         !scope->hasTrait<mlir::OpTrait::IsIsolatedFromAbove>())
    scope = scope->getParentOp();

  compilerinfra::IntegerRangeContext ranges(scope);
  if (ranges.valid() && op->getNumOperands() >= 2) {
    auto rL = ranges.query(op->getOperand(0));
    auto rR = ranges.query(op->getOperand(1));
    if (rL && rR && rL->smin().getBitWidth() > 0 &&
        rR->smin().getBitWidth() > 0 && rL->smin().getBitWidth() <= 64 &&
        rR->smin().getBitWidth() <= 64) {
      int64_t maxAbsL = std::max(std::abs(rL->smin().getSExtValue()),
                                 std::abs(rL->smax().getSExtValue()));
      int64_t maxAbsR = std::max(std::abs(rR->smin().getSExtValue()),
                                 std::abs(rR->smax().getSExtValue()));
      // Beware uninitialized full-64-bit bounds
      if (maxAbsL <= 32767 && maxAbsR <= 32767) {
        __int128 worst =
            static_cast<__int128>(groupK) * maxAbsL * maxAbsR;
        return worst <= 32767;
      }
    }
  }
  // If operand is explicitly si4/ui4 (`[-8, 7]` / `[0, 15]`) paired with `s8`
  // (`[-128, 127]`):
  if (fallbackWeightBits > 0 && fallbackWeightBits <= 4) {
    int64_t maxW = (int64_t(1) << fallbackWeightBits) - 1;
    __int128 worst = static_cast<__int128>(groupK) * maxW * 127;
    return worst <= 32767;
  }
  // General s8 x s8 (`127 * 127 = 16129`): safe iff groupK <= 2 (`2 * 16129 = 32258 <= 32767`)
  auto lhsSt = llvm::dyn_cast<mlir::ShapedType>(op->getOperand(0).getType());
  auto rhsSt = llvm::dyn_cast<mlir::ShapedType>(op->getOperand(1).getType());
  if (lhsSt && rhsSt && lhsSt.getElementType().isInteger(8) &&
      rhsSt.getElementType().isInteger(8)) {
    return groupK <= 2;
  }
  return false;
}

} // namespace tilelang_weft::cpu
