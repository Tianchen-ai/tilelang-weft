#pragma once

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Analysis/AliasAnalysis/LocalAliasAnalysis.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SmallVector.h"

namespace tilelang_weft::abi::tile {

// Climb view/slice/subview/bind_view/ptr_decl chains to the underlying memory
// origin SSA Value (either a LocalAllocOp result or an IsolatedFromAbove entry
// BlockArgument).
inline mlir::Value traceMemoryOrigin(mlir::Value v) {
  unsigned steps = 0;
  while (v && steps++ < 32) {
    mlir::Operation *def = v.getDefiningOp();
    if (!def)
      return v;
    llvm::StringRef name = def->getName().getStringRef();
    if ((name == "tl_tile.view_decl" || name == "tl_tile.ptr_decl" ||
         name == "tl_tile.bind_view" || name == "tl_tile.slice" ||
         name == "tl_tile.subview" || name == "tl_tile.field" ||
         name == "tl_tile.extract_field" || name == "tl_tile.interleave" ||
         name == "tl_weft.task_bind_view" || name == "tl_weft.task_slice" ||
         name == "tl_weft.task_subview" || name == "tl_weft.task_field" ||
         name == "tl_weft.task_extract_field") &&
        def->getNumOperands() >= 1) {
      v = def->getOperand(0);
      continue;
    }
    break;
  }
  return v;
}

inline bool isIsolatedLocalAlloc(mlir::Value origin) {
  if (!origin)
    return false;
  if (mlir::Operation *def = origin.getDefiningOp()) {
    llvm::StringRef name = def->getName().getStringRef();
    return name == "tl_tile.local_alloc" || name == "tl_weft.task_local_alloc";
  }
  return false;
}

inline bool containerArgsMayAlias(mlir::BlockArgument a,
                                  mlir::BlockArgument b) {
  if (a == b)
    return true;
  if (a.getOwner() != b.getOwner() || !a.getOwner()->isEntryBlock())
    return true;
  mlir::Operation *container =
      a.getOwner()->getParent() ? a.getOwner()->getParentOp() : nullptr;
  if (!container)
    return true;
  auto aliases = container->getAttrOfType<mlir::DenseI64ArrayAttr>("arg_aliases");
  if (!aliases)
    return true;
  unsigned ia = a.getArgNumber();
  unsigned ib = b.getArgNumber();
  llvm::ArrayRef<int64_t> arr = aliases.asArrayRef();
  if (ia >= arr.size() || ib >= arr.size())
    return true;
  int64_t ga = arr[ia];
  int64_t gb = arr[ib];
  if (ga < 0 || gb < 0)
    return true;
  return ga == gb;
}

struct TileViewAliasModel {
  mlir::AliasResult alias(mlir::Value lhs, mlir::Value rhs) {
    mlir::Value oL = traceMemoryOrigin(lhs);
    mlir::Value oR = traceMemoryOrigin(rhs);
    if (!oL || !oR)
      return mlir::AliasResult::MayAlias;
    if (oL == oR)
      return (lhs == rhs) ? mlir::AliasResult::MustAlias
                          : mlir::AliasResult::PartialAlias;
    bool locL = isIsolatedLocalAlloc(oL);
    bool locR = isIsolatedLocalAlloc(oR);
    if (locL && locR)
      return mlir::AliasResult::NoAlias;
    if (locL != locR)
      return mlir::AliasResult::NoAlias;
    auto argL = llvm::dyn_cast<mlir::BlockArgument>(oL);
    auto argR = llvm::dyn_cast<mlir::BlockArgument>(oR);
    if (argL && argR) {
      return containerArgsMayAlias(argL, argR) ? mlir::AliasResult::MayAlias
                                               : mlir::AliasResult::NoAlias;
    }
    return mlir::AliasResult::MayAlias;
  }

  mlir::ModRefResult getModRef(mlir::Operation *op, mlir::Value location) {
    if (op->getNumRegions() > 0 &&
        op->hasTrait<mlir::OpTrait::HasRecursiveMemoryEffects>()) {
      mlir::ModRefResult acc = mlir::ModRefResult::getNoModRef();
      op->walk([&](mlir::Operation *inner) {
        if (inner == op)
          return;
        if (inner->getNumRegions() > 0 &&
            inner->hasTrait<mlir::OpTrait::HasRecursiveMemoryEffects>())
          return;
        acc = acc.merge(getModRef(inner, location));
      });
      return acc;
    }
    auto mem = llvm::dyn_cast<mlir::MemoryEffectOpInterface>(op);
    if (!mem)
      return mlir::ModRefResult::getModAndRef();
    llvm::SmallVector<mlir::MemoryEffects::EffectInstance, 4> effects;
    mem.getEffects(effects);
    mlir::ModRefResult res = mlir::ModRefResult::getNoModRef();
    for (const auto &e : effects) {
      mlir::Value effVal = e.getValue();
      if (effVal && alias(effVal, location).isNo())
        continue;
      if (llvm::isa<mlir::MemoryEffects::Write, mlir::MemoryEffects::Free,
                    mlir::MemoryEffects::Allocate>(e.getEffect()))
        res = res.merge(mlir::ModRefResult::getMod());
      if (llvm::isa<mlir::MemoryEffects::Read>(e.getEffect()))
        res = res.merge(mlir::ModRefResult::getRef());
    }
    return res;
  }
};

inline mlir::AliasAnalysis buildTileAliasAnalysis(mlir::Operation *scopeRoot) {
  mlir::AliasAnalysis aa(scopeRoot);
  aa.addAnalysisImplementation(mlir::LocalAliasAnalysis());
  aa.addAnalysisImplementation(TileViewAliasModel());
  return aa;
}

} // namespace tilelang_weft::abi::tile
