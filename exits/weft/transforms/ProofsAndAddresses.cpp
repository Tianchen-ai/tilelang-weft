#include "../ir/Dialect.h"
#include "compilerinfra/Proofs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringExtras.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/ContainerTypeParse.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tw = tilelang_weft::weft;
namespace tab = tilelang_weft::abi::tile;

namespace {

uint64_t inferPtrElemBytes(Operation *op) {
  if (auto pTy = op->getAttrOfType<StringAttr>("ptr_type")) {
    StringRef s = pTy.getValue();
    if (s.contains("64"))
      return 8;
    if (s.contains("32"))
      return 4;
    if (s.contains("16"))
      return 2;
  }
  return 4;
}

std::string replaceWeftContainerShape(StringRef weftTy,
                                      ArrayRef<int64_t> newShape) {
  size_t encEnd = weftTy.find(">,");
  if (encEnd == StringRef::npos)
    return weftTy.str();
  size_t openBr = weftTy.find('[', encEnd + 2);
  if (openBr == StringRef::npos)
    return weftTy.str();
  size_t closeBr = weftTy.find(']', openBr);
  if (closeBr == StringRef::npos)
    return weftTy.str();

  SmallVector<std::string, 4> parts;
  parts.reserve(newShape.size());
  for (int64_t d : newShape)
    parts.push_back(std::to_string(d));
  std::string joined = "[" + llvm::join(parts, ", ") + "]";
  return (weftTy.substr(0, openBr) + joined + weftTy.substr(closeBr + 1)).str();
}

// When `proveTailAccess` leaves a dynamic `TaskSubviewOp` unproven
// (`tl_weft.tail_proof == "conservative_predicated"`), materialize clamped
// dynamic subview extents (`min(tile_ext, max(0, parent_dim - dyn_off))`) via
// `TaskLocalShapeOp` whenever downstream users partition/query the subview via
// `TaskExtentOp` / `TaskSliceOp("domain")` so RISC-V RVV `vsetvli` predicates
// exact partial tail elements without reading or writing out of bounds.
void materializeConservativeSubviewTailIfEligible(tw::TaskSubviewOp sub,
                                                  int64_t &nextLsId) {
  auto tp = sub->getAttrOfType<StringAttr>("tl_weft.tail_proof");
  if (!tp || tp.getValue() != "conservative_predicated")
    return;

  SmallVector<int64_t, 4> inShape, outShape;
  if (!tab::parseWeftContainerShape(sub.getInSliceType(), inShape) ||
      !tab::parseWeftContainerShape(sub.getOutSliceType(), outShape))
    return;

  ArrayRef<int64_t> sOffs = sub.getStaticOffsets();
  ArrayRef<int64_t> sExts = sub.getStaticExtents();
  if (sOffs.size() != inShape.size() || sExts.size() != inShape.size() ||
      outShape.size() != inShape.size())
    return;

  SmallVector<bool, 4> clampAxis(inShape.size(), false);
  SmallVector<bool, 4> staticClampAxis(inShape.size(), false);
  bool anyClamp = false;
  for (size_t d = 0; d < inShape.size(); ++d) {
    if (sOffs[d] == -1 && sExts[d] > 0 && inShape[d] > 0 &&
        (inShape[d] % sExts[d] != 0 || inShape[d] < sExts[d])) {
      clampAxis[d] = true;
      anyClamp = true;
    } else if (sOffs[d] >= 0 && sExts[d] > 0 && inShape[d] > 0 &&
               sOffs[d] < inShape[d] && sOffs[d] + sExts[d] > inShape[d]) {
      staticClampAxis[d] = true;
      anyClamp = true;
    }
  }
  if (!anyClamp)
    return;

  // Verify every user of `sub` is either `TaskExtentOp` or `TaskSliceOp` with
  // `"domain"` selector on each clamped axis (so `TaskAdmitOp`/`TaskCommitOp`
  // keep their static partition shapes).
  for (Operation *user : sub.getRes().getUsers()) {
    if (isa<tw::TaskExtentOp>(user))
      continue;
    if (auto sl = dyn_cast<tw::TaskSliceOp>(user)) {
      ArrayRef<Attribute> sels = sl.getSelectors().getValue();
      if (sels.size() != inShape.size())
        return;
      for (size_t d = 0; d < inShape.size(); ++d) {
        if ((clampAxis[d] || staticClampAxis[d]) &&
            cast<StringAttr>(sels[d]).getValue() != "domain")
          return;
      }
      continue;
    }
    return;
  }

  OpBuilder b(sub);
  Location loc = sub.getLoc();
  Type idxTy = b.getIndexType();
  Type i1Ty = b.getI1Type();
  auto emptyAxes = b.getDenseI64ArrayAttr({});

  SmallVector<Value, 4> dynOffOps(sub.getDynOperands().begin(),
                                  sub.getDynOperands().end());
  SmallVector<Value, 4> dynExtOps;
  SmallVector<int64_t, 4> newStaticExts(sExts.begin(), sExts.end());
  SmallVector<int64_t, 4> newOutShape(outShape.begin(), outShape.end());

  unsigned dynIdx = 0;
  for (size_t d = 0; d < inShape.size(); ++d) {
    Value dynOff;
    if (sOffs[d] == -1) {
      if (dynIdx >= dynOffOps.size())
        return;
      dynOff = dynOffOps[dynIdx++];
    }
    if (staticClampAxis[d]) {
      int64_t clampedStatic = inShape[d] - sOffs[d];
      newStaticExts[d] = clampedStatic;
      newOutShape[d] = clampedStatic;
      continue;
    }
    if (!clampAxis[d])
      continue;

    Value cZero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value cDim = b.create<arith::ConstantIndexOp>(loc, inShape[d]);
    Value cExt = b.create<arith::ConstantIndexOp>(loc, sExts[d]);

    Value inRange = b.create<tw::TaskCompareOp>(
        loc, i1Ty, dynOff, cDim, b.getStringAttr("lt"), emptyAxes, emptyAxes,
        emptyAxes);
    Value diff = b.create<tw::TaskBinaryOp>(
        loc, idxTy, cDim, dynOff, b.getStringAttr("sub"), emptyAxes, emptyAxes,
        emptyAxes);
    Value rem = b.create<tw::TaskSelectOp>(
        loc, idxTy, inRange, diff, cZero, emptyAxes, emptyAxes, emptyAxes,
        emptyAxes, StringAttr{});
    Value ltExt = b.create<tw::TaskCompareOp>(
        loc, i1Ty, rem, cExt, b.getStringAttr("lt"), emptyAxes, emptyAxes,
        emptyAxes);
    Value clamped = b.create<tw::TaskSelectOp>(
        loc, idxTy, ltExt, rem, cExt, emptyAxes, emptyAxes, emptyAxes,
        emptyAxes, StringAttr{});

    int64_t lsId = nextLsId++;
    Value lsVal = b.create<tw::TaskLocalShapeOp>(
        loc, idxTy, clamped, b.getI64IntegerAttr(lsId));

    newStaticExts[d] = -1;
    newOutShape[d] = -lsId;
    dynExtOps.push_back(lsVal);
  }

  SmallVector<Value, 6> allDynOps;
  allDynOps.append(dynOffOps.begin(), dynOffOps.end());
  allDynOps.append(dynExtOps.begin(), dynExtOps.end());

  std::string newOutSliceTy =
      replaceWeftContainerShape(sub.getOutSliceType(), newOutShape);
  StringAttr newOutAttr = b.getStringAttr(newOutSliceTy);

  auto newSub = b.create<tw::TaskSubviewOp>(
      loc, idxTy, sub.getSlice(), allDynOps, sub.getStaticOffsetsAttr(),
      b.getDenseI64ArrayAttr(newStaticExts), sub.getInSliceTypeAttr(),
      newOutAttr);
  if (auto ab = sub->getAttr("tl_weft.addr_bits"))
    newSub->setAttr("tl_weft.addr_bits", ab);
  if (auto ar = sub->getAttr("tl_weft.addr_reason"))
    newSub->setAttr("tl_weft.addr_reason", ar);
  newSub->setAttr("tl_weft.tail_proof", tp);

  for (Operation *user : llvm::make_early_inc_range(sub.getRes().getUsers())) {
    if (auto ex = dyn_cast<tw::TaskExtentOp>(user))
      ex.setHandleTypeAttr(newOutAttr);
    else if (auto sl = dyn_cast<tw::TaskSliceOp>(user))
      sl.setViewTypeAttr(newOutAttr);
  }
  sub.getRes().replaceAllUsesWith(newSub.getRes());
  sub.erase();
}

struct ProofsAndAddressesPass
    : public PassWrapper<ProofsAndAddressesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProofsAndAddressesPass)

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    mod.walk([&](tw::ProgramOp prog) {
      int64_t kernelAddrBits = 64;
      int64_t nextLsId = (int64_t(1) << 33);
      IntegerRangeContext ranges(prog);
      prog.getTask().walk([&](tw::TaskKernelOp kernel) {
        OpBuilder b(kernel.getContext());

        unsigned addrOpCount = 0;
        bool allAddrNarrow = true;

        // 1. Non-deprecated 0.5.3+ IR-derived proveNarrowAddress per AddressOpInterface op
        kernel.walk([&](Operation *op) {
          if (!isa<AddressOpInterface>(op))
            return;
          ++addrOpCount;
          AddressProofOptions opts;
          opts.targetBitwidth = 32;
          opts.fallbackBitwidth = 64;
          opts.isSigned = true;
          opts.requireNonNegative = true;
          opts.elementByteScale = inferPtrElemBytes(op);
          AddressProof proof = proveNarrowAddress(op, opts, &ranges);
          unsigned chosen = proof.proven ? proof.chosenBitwidth : 64;
          op->setAttr("tl_weft.addr_bits", b.getI32IntegerAttr(chosen));
          if (!proof.proven || chosen != 32) {
            allAddrNarrow = false;
            if (!proof.reason.empty())
              op->setAttr("tl_weft.addr_reason", b.getStringAttr(proof.reason));
          }
        });

        // If kernel has zero AddressOpInterface ops, also check isolated kernel roots
        if (addrOpCount == 0) {
          AddressProof kProof = proveNarrowAddress(kernel.getOperation(), {}, &ranges);
          allAddrNarrow = kProof.proven && kProof.chosenBitwidth == 32;
        }
        kernelAddrBits = allAddrNarrow ? 32 : 64;
        kernel->setAttr("tl_weft.addr_bits",
                        b.getI32IntegerAttr(static_cast<int32_t>(kernelAddrBits)));

        // 2. Non-deprecated 0.5.3+ IR-derived proveTailAccess per TiledAccessOpInterface op
        SmallVector<tw::TaskSubviewOp, 8> unprovenSubviews;
        kernel.walk([&](Operation *op) {
          if (!isa<TiledAccessOpInterface>(op))
            return;
          TailProof tail = proveTailAccess(op, &ranges);
          StringRef tag = "conservative_predicated";
          if (tail.proven) {
            if (tail.kind == TailKind::ExactInBounds)
              tag = "exact_in_bounds";
            else if (tail.kind == TailKind::PaddedSafe)
              tag = "padded_safe";
            else if (tail.kind == TailKind::MaskedSafe)
              tag = "masked_safe";
          }
          op->setAttr("tl_weft.tail_proof", b.getStringAttr(tag));
          if (tag == "conservative_predicated") {
            if (auto sub = dyn_cast<tw::TaskSubviewOp>(op))
              unprovenSubviews.push_back(sub);
          }
        });

        // 3. Materialize clamped dynamic extents (`vsetvli` predicated tails) on
        // unproven dynamic `TaskSubviewOp`s!
        for (tw::TaskSubviewOp sub : unprovenSubviews)
          materializeConservativeSubviewTailIfEligible(sub, nextLsId);
      });

      // Propagate proven narrow/wide address width onto HostDispatchGridOp
      prog.getHost().walk([&](tw::HostDispatchGridOp disp) {
        OpBuilder b(disp.getContext());
        disp.setAddrBitsAttr(b.getI64IntegerAttr(kernelAddrBits));
      });
    });
  }
};

} // namespace

void addProofsAndAddressesPass(OpPassManager &pm) {
  pm.addPass(std::make_unique<ProofsAndAddressesPass>());
}

} // namespace CI_UNIT_NAMESPACE
