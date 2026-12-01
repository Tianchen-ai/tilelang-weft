#pragma once

#include "compilerinfra/Proofs.h"
#include "mlir/IR/BuiltinOps.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/CostFacts.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/ViewAlias.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include "tilelang_weft/levels/storage/supply/abi/SupplyABI.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace tilelang_weft::supply {

struct SupplyWorkloadGeometry {
  int64_t m = 1;
  int64_t n = 256;
  int64_t k = 64;
  int64_t bm = 1;
  int64_t bn = 64;
  int64_t bk = 64;
  int64_t kIters = 1;
  double rawWeightBytesPerElem = 4.0;
  double unpackedWeightBytesPerElem = 4.0;
  double actBytesPerElem = 4.0;
  double unpackOpsPerElem = 0.0;
  double stageBytes = 4096.0;
  int64_t accGroups = 4;
  int64_t stageGroups = 4;
  int64_t baseLiveVecGroups = 6;
  int64_t innerElems = 256;
  int64_t elemBytes = 4;
  int64_t lutEntries = 0;
  int64_t lutPackedPerWord = 1;
  bool hasContraction = false;
  bool isQuantized = false;
};

inline SupplyWorkloadGeometry analyzeSupplyGeometry(mlir::Operation *rootOp) {
  namespace tl = tilelang_weft::tile;
  namespace tc = tilelang_weft::cpu;
  namespace tab = tilelang_weft::abi::tile;
  namespace cab = tilelang_weft::abi::cpu;

  SupplyWorkloadGeometry g;
  if (!rootOp)
    return g;
  mlir::Operation *scope = rootOp;
  while (scope->getParentOp() && !llvm::isa<ProgramOp, mlir::ModuleOp>(scope))
    scope = scope->getParentOp();

  int64_t encElems = 0, encBits = 0, maxFieldBits = 0;
  int64_t lutElems = 0, lutPack = 1;
  scope->walk([&](tl::EncodingDeclOp ed) {
    int64_t e = ed.getElements();
    int64_t sb = ed.getStorageBits();
    if (e >= 2 && e <= 8 && sb == e * 8) {
      lutPack = std::max<int64_t>(lutPack, e);
      return;
    }
    bool q8Partner =
        (e == 32 && (sb == 272 || sb == 288)) || (e == 256 && sb == 2336);
    if (encElems == 0 || !q8Partner) {
      encElems = e;
      encBits = sb;
      maxFieldBits = 0;
      for (mlir::Attribute ftAttr : ed.getFieldTypes()) {
        llvm::StringRef ft = llvm::cast<mlir::StringAttr>(ftAttr).getValue();
        if (ft == "u2" || ft == "ui2")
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

  scope->walk([&](tl::LookupOp lkp) {
    if (auto st = llvm::dyn_cast<mlir::ShapedType>(lkp.getTable().getType()))
      if (st.hasStaticShape())
        lutElems = std::max<int64_t>(lutElems, st.getNumElements());
  });
  scope->walk([&](tl::ExtractOp ext) {
    auto st = llvm::dyn_cast<mlir::ShapedType>(ext.getInput().getType());
    if (st && st.hasStaticShape() && st.getRank() == 1 &&
        !ext.getIndices().empty() &&
        llvm::isa<mlir::ShapedType>(ext.getIndices()[0].getType())) {
      lutElems = std::max<int64_t>(lutElems, st.getNumElements());
    }
  });
  if (lutElems >= 256 && lutPack == 1)
    lutPack = 8; // IQ2/IQ3 packed grid word fallback
  else if (lutElems > 16 && lutPack == 1)
    lutPack = 4;
  else if (lutElems > 0 && lutPack == 1)
    lutPack = 2;

  auto schema = tab::classifyRecordSchema(encElems, encBits, maxFieldBits,
                                          lutElems, lutPack);
  g.isQuantized = schema.isQuantized;
  g.lutEntries = schema.lutEntries;
  g.lutPackedPerWord = schema.lutPackedPerWord;
  if (schema.isQuantized) {
    g.rawWeightBytesPerElem = schema.rawBytesPerElem;
    g.unpackedWeightBytesPerElem = schema.unpackedBytesPerElem;
    g.unpackOpsPerElem = schema.unpackOpsPerElem;
    g.elemBytes = 1;
  }

  llvm::SmallVector<llvm::SmallVector<int64_t, 4>, 4> viewShapes;
  scope->walk([&](tl::ViewDeclOp vd) {
    llvm::SmallVector<int64_t, 4> dims(vd.getShape().begin(),
                                       vd.getShape().end());
    for (int64_t &d : dims)
      if (d <= 0)
        d = 1024;
    if (!dims.empty())
      viewShapes.push_back(dims);
  });

  int64_t microM = 1, microN = 1;
  scope->walk([&](mlir::Operation *op) {
    if (llvm::isa<tc::ContractOp, tc::DotOp, tl::MacGroupsOp>(op)) {
      g.hasContraction = true;
      auto lSt = llvm::dyn_cast<mlir::ShapedType>(op->getOperand(0).getType());
      auto rSt = llvm::dyn_cast<mlir::ShapedType>(op->getOperand(1).getType());
      auto oSt = op->getNumResults() > 0
                     ? llvm::dyn_cast<mlir::ShapedType>(op->getResult(0).getType())
                     : mlir::ShapedType{};
      if (lSt && lSt.getElementType().isIntOrFloat())
        g.actBytesPerElem =
            std::max<double>(1.0, lSt.getElementType().getIntOrFloatBitWidth() / 8.0);
      if (!g.isQuantized && rSt && rSt.getElementType().isIntOrFloat()) {
        double rb =
            std::max<double>(1.0, rSt.getElementType().getIntOrFloatBitWidth() / 8.0);
        g.rawWeightBytesPerElem = rb;
        g.unpackedWeightBytesPerElem = rb;
        g.elemBytes = static_cast<int64_t>(rb);
      }
      if (oSt && oSt.hasRank() && oSt.getRank() >= 2) {
        microM = std::max<int64_t>(microM, std::max<int64_t>(1, oSt.getDimSize(0)));
        microN = std::max<int64_t>(microN, std::max<int64_t>(1, oSt.getDimSize(1)));
        g.bm = microM;
        g.bn = microN;
      }
      if (lSt && lSt.hasRank() && lSt.getRank() >= 1)
        g.bk = std::max<int64_t>(1, lSt.getShape().back());
    }
  });

  if (auto tb = scope->getAttrOfType<mlir::DenseI64ArrayAttr>(
          cab::kTileBlockingAttr)) {
    if (tb.size() == 3) {
      g.bm = std::max<int64_t>(1, tb[0]);
      g.bn = std::max<int64_t>(1, tb[1]);
      g.bk = std::max<int64_t>(1, tb[2]);
    }
  }

  if (g.hasContraction && viewShapes.size() >= 2) {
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
    } else {
      g.k = first.back();
    }
  } else if (!viewShapes.empty()) {
    g.m = viewShapes.back().size() >= 2 ? viewShapes.back()[0] : 1;
    g.n = viewShapes.back().back();
    g.k = std::max<int64_t>(64, g.n);
  }

  g.kIters = std::max<int64_t>(1, (g.k + g.bk - 1) / std::max<int64_t>(1, g.bk));
  scope->walk([&](tl::ForOp loop) {
    if (auto cLb = loop.getLb().getDefiningOp<tl::ConstOp>()) {
      if (auto cUb = loop.getUb().getDefiningOp<tl::ConstOp>()) {
        if (auto cSt = loop.getStep().getDefiningOp<tl::ConstOp>()) {
          int64_t lb = 0, ub = 0, st = 1;
          if (!cLb.getLit().trim().getAsInteger(10, lb) &&
              !cUb.getLit().trim().getAsInteger(10, ub) &&
              !cSt.getLit().trim().getAsInteger(10, st) && ub > lb && st > 0) {
            g.kIters = std::max<int64_t>(g.kIters, (ub - lb + st - 1) / st);
          }
        }
      }
    }
  });

  double effBM = std::min<double>(g.m, g.bm);
  double effBN = std::min<double>(g.n, g.bn);
  double effBK = std::min<double>(g.k, g.bk);
  g.stageBytes =
      std::max(512.0, effBM * effBK * g.actBytesPerElem +
                          effBK * effBN * g.unpackedWeightBytesPerElem);
  int64_t microElems = microM * microN;
  g.accGroups = (g.hasContraction && !g.isQuantized && microM > 1 && microN > 1)
                    ? std::clamp<int64_t>((microElems + 15) / 16, 2, 13)
                    : std::clamp<int64_t>(
                          static_cast<int64_t>(std::ceil(effBM * effBN / 32.0)),
                          2, 8);
  g.stageGroups = g.isQuantized ? 6 : 4;
  g.baseLiveVecGroups =
      g.isQuantized
          ? (g.lutEntries > 0 ? 8 : 6)
          : ((g.hasContraction && microM > 1 && microN > 1)
                 ? (microElems >= 256 ? 15 : std::max<int64_t>(4, g.accGroups + 2))
                 : 4);
  g.innerElems = std::max<int64_t>(64, g.hasContraction ? g.k : g.n);
  return g;
}

// Verify via compilerinfra::proveValueReplay (`0.5.3+` IR-derived overload +
// TileViewAliasModel) that hoisting activation / panel reads across the
// program's replay sites has zero intervening clobbers or loop backedge writes.
inline llvm::Error verifyPanelReplaySafety(mlir::Operation *progOp) {
  namespace tl = tilelang_weft::tile;
  namespace tab = tilelang_weft::abi::tile;
  if (!progOp)
    return llvm::Error::success();

  mlir::AliasAnalysis aa = tab::buildTileAliasAnalysis(progOp);

  // Group all memory read ops (`tl_tile.admit`, `tl_tile.ptr_load`) by their
  // underlying container origin (`BlockArgument` or `LocalAllocOp`), filtering
  // to external input containers (`BlockArgument`s) that panel-residency hoists.
  llvm::DenseMap<mlir::Value, llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>, 4>>
      readsByOrigin;

  // Collect external containers explicitly written inside the program (workspace
  // or accumulator outputs); panel-residency only hoists read-only input tensors,
  // while still catching MayAlias clobbers when an input aliases a written output!
  llvm::DenseSet<mlir::Value> writtenOrigins;
  progOp->walk([&](mlir::Operation *op) {
    mlir::Value dstHandle;
    if (auto cm = llvm::dyn_cast<tl::CommitOp>(op))
      dstHandle = cm.getSlice();
    else if (auto ps = llvm::dyn_cast<tl::PtrStoreOp>(op))
      dstHandle = ps.getPtr();
    if (!dstHandle)
      return;
    if (mlir::Value wo = tab::traceMemoryOrigin(dstHandle))
      writtenOrigins.insert(wo);
  });

  progOp->walk([&](mlir::Operation *op) {
    mlir::Value handle;
    if (auto adm = llvm::dyn_cast<tl::AdmitOp>(op))
      handle = adm.getSlice();
    else if (auto pl = llvm::dyn_cast<tl::PtrLoadOp>(op))
      handle = pl.getPtr();
    if (!handle)
      return;
    mlir::Value origin = tab::traceMemoryOrigin(handle);
    if (!origin || !llvm::isa<mlir::BlockArgument>(origin))
      return;
    if (writtenOrigins.contains(origin))
      return;
    readsByOrigin[origin].push_back({op, handle});
  });

  // 1. Check multi-site reads of the same external container via proveValueReplay.
  for (auto &[origin, sites] : readsByOrigin) {
    if (sites.size() >= 2) {
      auto *firstOp = sites.front().first;
      auto *lastOp = sites.back().first;
      if (firstOp != lastOp) {
        compilerinfra::ReplayProof proof = compilerinfra::proveValueReplay(
            firstOp, lastOp, {sites.front().second}, &aa);
        if (!proof.proven) {
          return llvm::createStringError("proveValueReplay rejected hoist: " +
                                         proof.reason);
        }
      }
    }
    // 2. Also check single-site reads inside loops against the terminator of the
    // enclosing region so backedge / aliased output writes are caught!
    auto *firstOp = sites.front().first;
    mlir::Operation *term = progOp->getRegion(0).front().getTerminator();
    if (term && firstOp != term) {
      compilerinfra::ReplayProof proof = compilerinfra::proveValueReplay(
          firstOp, term, {sites.front().second}, &aa);
      if (!proof.proven) {
        return llvm::createStringError(
            "proveValueReplay detected intervening/aliased clobber: " +
            proof.reason);
      }
    }
  }
  return llvm::Error::success();
}

} // namespace tilelang_weft::supply
