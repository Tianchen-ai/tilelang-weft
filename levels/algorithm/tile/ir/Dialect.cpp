#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/ContainerTypeParse.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/ViewAlias.h"
#include <algorithm>

#include "tilelang_weft/levels/algorithm/tile/Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "tilelang_weft/levels/algorithm/tile/Ops.cpp.inc"

namespace tilelang_weft::tile {
namespace {
using namespace compilerinfra;
using namespace mlir;
namespace tab = tilelang_weft::abi::tile;

std::optional<int64_t> tryConstInt(Value v) {
  if (!v)
    return std::nullopt;
  if (auto c = v.getDefiningOp<ConstOp>()) {
    int64_t val = 0;
    if (!c.getLit().trim().getAsInteger(10, val))
      return val;
  }
  if (auto ac = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto ia = dyn_cast<IntegerAttr>(ac.getValue()))
      if (ia.getValue().getSignificantBits() <= 64)
        return ia.getValue().getSExtValue();
  }
  return std::nullopt;
}

ConstantIntRanges makeSignedUnsignedRange(unsigned bw, int64_t lo, int64_t hi) {
  APInt sLo(bw, lo, /*isSigned=*/true);
  APInt sHi(bw, hi, /*isSigned=*/true);
  auto sRng = ConstantIntRanges::fromSigned(sLo, sHi);
  if (lo >= 0 && hi >= lo) {
    APInt uLo(bw, static_cast<uint64_t>(lo), /*isSigned=*/false);
    APInt uHi(bw, static_cast<uint64_t>(hi), /*isSigned=*/false);
    return sRng.intersection(ConstantIntRanges::fromUnsigned(uLo, uHi));
  }
  return sRng;
}

struct ForIndexedRegionModel
    : public IndexedRegionOpInterface::ExternalModel<ForIndexedRegionModel,
                                                     ForOp> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   RegionIndexBounds &out) const {
    auto loop = cast<ForOp>(op);
    if (arg.getOwner() != &loop.getBody().front() || arg.getArgNumber() != 0)
      return failure();
    if (auto cLb = tryConstInt(loop.getLb()))
      out.staticLower = *cLb;
    else
      out.dynamicLower = loop.getLb();
    if (auto cUb = tryConstInt(loop.getUb()))
      out.staticUpperExclusive = *cUb;
    else
      out.dynamicUpperExclusive = loop.getUb();
    if (auto cSt = tryConstInt(loop.getStep()))
      out.staticStep = *cSt;
    else
      out.dynamicStep = loop.getStep();
    return success();
  }
};

struct LevelIndexedRegionModel
    : public IndexedRegionOpInterface::ExternalModel<LevelIndexedRegionModel,
                                                     LevelOp> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   RegionIndexBounds &out) const {
    auto lvl = cast<LevelOp>(op);
    Block *owner = arg.getOwner();
    if ((owner != &lvl.getStagedRegion().front() &&
         owner != &lvl.getBodyRegion().front()) ||
        arg.getArgNumber() != 0)
      return failure();
    out.staticLower = 0;
    out.staticStep = 1;
    if (auto dom = lvl.getDomain().getDefiningOp<DomainOp>()) {
      auto cExt = tryConstInt(dom.getExtent());
      auto cPart = tryConstInt(dom.getPart());
      if (cExt && cPart && *cExt > 0 && *cPart > 0) {
        out.staticUpperExclusive = (*cExt + *cPart - 1) / *cPart;
        return success();
      }
      out.dynamicUpperExclusive = dom.getExtent();
      return success();
    }
    return failure();
  }
};

struct SliceAddressModel
    : public AddressOpInterface::ExternalModel<SliceAddressModel, SliceOp> {
  LogicalResult getLinearAddress(Operation *op,
                                 LinearAddressDescriptor &out) const {
    auto sl = cast<SliceOp>(op);
    out.baseContainer = sl.getView();
    out.constantOffset = 0;
    SmallVector<int64_t, 4> shape, strides;
    if (!tab::parseWeftContainerShape(sl.getViewType(), shape))
      return failure();
    tab::computeRowMajorStrides(shape, strides, ShapedType::kDynamic);
    ArrayRef<Attribute> sels = sl.getSelectors().getValue();
    unsigned idxPos = 0;
    for (size_t d = 0; d < sels.size() && d < strides.size(); ++d) {
      if (cast<StringAttr>(sels[d]).getValue() == "index") {
        if (idxPos >= sl.getIndices().size())
          return failure();
        out.coordinates.push_back(sl.getIndices()[idxPos++]);
        out.staticStrides.push_back(strides[d]);
      }
    }
    return success();
  }
};

struct SubviewAddressAndAccessModel {
  static LogicalResult fillAddress(SubviewOp sub, LinearAddressDescriptor &out) {
    out.baseContainer = sub.getSlice();
    out.constantOffset = 0;
    if (auto parentSl = sub.getSlice().getDefiningOp<SliceOp>()) {
      SliceAddressModel sm;
      if (failed(sm.getLinearAddress(parentSl, out)))
        return failure();
    }
    SmallVector<int64_t, 4> inShape, strides;
    if (!tab::parseWeftContainerShape(sub.getInSliceType(), inShape))
      return failure();
    tab::computeRowMajorStrides(inShape, strides, ShapedType::kDynamic);
    ArrayRef<int64_t> sOffs = sub.getStaticOffsets();
    unsigned dynIdx = 0;
    for (size_t d = 0; d < sOffs.size() && d < strides.size(); ++d) {
      if (sOffs[d] == -1) {
        if (dynIdx >= sub.getDynOperands().size())
          return failure();
        out.coordinates.push_back(sub.getDynOperands()[dynIdx++]);
        out.staticStrides.push_back(strides[d]);
      } else if (sOffs[d] > 0) {
        if (strides[d] == ShapedType::kDynamic)
          return failure();
        out.constantOffset += sOffs[d] * strides[d];
      }
    }
    return success();
  }

  static LogicalResult fillAxes(SubviewOp sub,
                                SmallVectorImpl<AccessAxis> &out) {
    SmallVector<int64_t, 4> inShape;
    if (!tab::parseWeftContainerShape(sub.getInSliceType(), inShape))
      return failure();
    ArrayRef<int64_t> sOffs = sub.getStaticOffsets();
    ArrayRef<int64_t> sExts = sub.getStaticExtents();
    if (sOffs.size() != inShape.size() || sExts.size() != inShape.size())
      return failure();
    unsigned dynIdx = 0;
    for (size_t d = 0; d < inShape.size(); ++d) {
      AccessAxis ax;
      ax.container = sub.getSlice();
      ax.containerDim = static_cast<unsigned>(d);
      if (inShape[d] > 0)
        ax.staticExtent = inShape[d];
      int64_t tileSz = std::max<int64_t>(1, sExts[d]);
      if (sOffs[d] == -1) {
        if (dynIdx >= sub.getDynOperands().size())
          return failure();
        ax.coord = sub.getDynOperands()[dynIdx++];
        ax.tileSize = tileSz;
      } else {
        ax.entireAxisFromZero = true;
        ax.tileSize = std::max<int64_t>(0, sOffs[d]) + tileSz;
      }
      ax.step = 1;
      out.push_back(ax);
    }
    return success();
  }
};

struct SubviewAddressModel
    : public AddressOpInterface::ExternalModel<SubviewAddressModel, SubviewOp> {
  LogicalResult getLinearAddress(Operation *op,
                                 LinearAddressDescriptor &out) const {
    return SubviewAddressAndAccessModel::fillAddress(cast<SubviewOp>(op), out);
  }
};

struct SubviewTiledAccessModel
    : public TiledAccessOpInterface::ExternalModel<SubviewTiledAccessModel,
                                                   SubviewOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &out) const {
    return SubviewAddressAndAccessModel::fillAxes(cast<SubviewOp>(op), out);
  }
};

struct AdmitTiledAccessModel
    : public TiledAccessOpInterface::ExternalModel<AdmitTiledAccessModel,
                                                   AdmitOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &out) const {
    auto adm = cast<AdmitOp>(op);
    if (auto sub = adm.getSlice().getDefiningOp<SubviewOp>())
      return SubviewAddressAndAccessModel::fillAxes(sub, out);
    SmallVector<int64_t, 4> slShape;
    if (!tab::parseWeftContainerShape(adm.getSliceType(), slShape))
      return failure();
    auto resSt = dyn_cast<ShapedType>(adm.getRes().getType());
    for (size_t d = 0; d < slShape.size(); ++d) {
      AccessAxis ax;
      ax.container = adm.getSlice();
      ax.containerDim = static_cast<unsigned>(d);
      if (slShape[d] > 0)
        ax.staticExtent = slShape[d];
      ax.entireAxisFromZero = true;
      ax.tileSize = (resSt && static_cast<int64_t>(d) < resSt.getRank() &&
                     resSt.getDimSize(d) > 0)
                        ? resSt.getDimSize(d)
                        : std::max<int64_t>(1, slShape[d]);
      out.push_back(ax);
    }
    return success();
  }
};

struct CommitTiledAccessModel
    : public TiledAccessOpInterface::ExternalModel<CommitTiledAccessModel,
                                                   CommitOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &out) const {
    auto com = cast<CommitOp>(op);
    if (auto sub = com.getSlice().getDefiningOp<SubviewOp>())
      return SubviewAddressAndAccessModel::fillAxes(sub, out);
    SmallVector<int64_t, 4> slShape;
    if (!tab::parseWeftContainerShape(com.getSliceType(), slShape))
      return failure();
    auto valSt = dyn_cast<ShapedType>(com.getValue().getType());
    for (size_t d = 0; d < slShape.size(); ++d) {
      AccessAxis ax;
      ax.container = com.getSlice();
      ax.containerDim = static_cast<unsigned>(d);
      if (slShape[d] > 0)
        ax.staticExtent = slShape[d];
      ax.entireAxisFromZero = true;
      ax.tileSize = (valSt && static_cast<int64_t>(d) < valSt.getRank() &&
                     valSt.getDimSize(d) > 0)
                        ? valSt.getDimSize(d)
                        : std::max<int64_t>(1, slShape[d]);
      out.push_back(ax);
    }
    return success();
  }
};

template <typename ConcretePtrOp>
struct PtrAddressModel
    : public AddressOpInterface::ExternalModel<PtrAddressModel<ConcretePtrOp>,
                                               ConcretePtrOp> {
  LogicalResult getLinearAddress(Operation *op,
                                 LinearAddressDescriptor &out) const {
    auto pop = cast<ConcretePtrOp>(op);
    out.baseContainer = pop.getPtr();
    out.coordinates.push_back(pop.getOffsets());
    out.staticStrides.push_back(1);
    out.constantOffset = 0;
    return success();
  }
};

template <typename ConcretePtrOp>
struct PtrTiledAccessModel
    : public TiledAccessOpInterface::ExternalModel<
          PtrTiledAccessModel<ConcretePtrOp>, ConcretePtrOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &out) const {
    auto pop = cast<ConcretePtrOp>(op);
    AccessAxis ax;
    ax.container = pop.getPtr();
    ax.containerDim = 0;
    Value origin = tab::traceMemoryOrigin(pop.getPtr());
    if (auto la = origin ? origin.getDefiningOp<LocalAllocOp>() : LocalAllocOp{})
      ax.staticExtent = la.getElements();
    ax.coord = pop.getOffsets();
    ax.tileSize = 1;
    ax.step = 1;
    if (Value m = pop.getMask())
      ax.maskPredicate = m;
    out.push_back(ax);
    return success();
  }
};

} // namespace

void LocalShapeOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                                     SetIntRangeFn setResultRanges) {
  if (!argRanges.empty())
    setResultRanges(getRes(), argRanges[0]);
}

void CeilDivUiOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                                    SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64 || argRanges.size() < 2)
    return;
  const APInt &lLo = argRanges[0].umin();
  const APInt &lHi = argRanges[0].umax();
  const APInt &rLo = argRanges[1].umin();
  const APInt &rHi = argRanges[1].umax();
  if (rLo.isZero() || rHi.isZero()) {
    setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
    return;
  }
  APInt lo = lLo.isZero() ? APInt(bw, 0)
                          : (lLo - APInt(bw, 1)).udiv(rHi) + APInt(bw, 1);
  APInt hi = lHi.isZero() ? APInt(bw, 0)
                          : (lHi - APInt(bw, 1)).udiv(rLo) + APInt(bw, 1);
  auto uRng = ConstantIntRanges::fromUnsigned(lo, hi);
  if (!hi.isSignBitSet())
    uRng = uRng.intersection(ConstantIntRanges::fromSigned(lo, hi));
  setResultRanges(getRes(), uRng);
}

void ExtentOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                                 SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  SmallVector<int64_t, 4> shape;
  int64_t ax = getAxis();
  if (tab::parseWeftContainerShape(getHandleType(), shape) && ax >= 0 &&
      static_cast<size_t>(ax) < shape.size() && shape[ax] > 0) {
    setResultRanges(getRes(), makeSignedUnsignedRange(bw, shape[ax], shape[ax]));
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void ConstOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                                SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  llvm::StringRef lit = getLit().trim();
  if (bw == 1) {
    bool b = (lit == "true" || lit == "1");
    setResultRanges(getRes(),
                    ConstantIntRanges::constant(APInt(1, b ? 1 : 0)));
    return;
  }
  int64_t sval = 0;
  if (!lit.getAsInteger(10, sval)) {
    setResultRanges(getRes(), makeSignedUnsignedRange(bw, sval, sval));
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void IotaOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                               SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  int64_t s = getStart();
  int64_t e = getEnd();
  if (e > s)
    setResultRanges(getRes(), makeSignedUnsignedRange(bw, s, e - 1));
  else
    setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void FillTileOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                                   SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  if (!argRanges.empty() && argRanges[0].smin().getBitWidth() == bw) {
    setResultRanges(getRes(), argRanges[0]);
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void CastOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                               SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  if (argRanges.empty() || argRanges[0].smin().getBitWidth() == 0 ||
      argRanges[0].smin().getBitWidth() > 64) {
    setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
    return;
  }
  Type inElem = getInput().getType();
  if (auto st = dyn_cast<ShapedType>(inElem))
    inElem = st.getElementType();
  bool inUnsigned = inElem.isUnsignedInteger();
  int64_t lo = inUnsigned ? static_cast<int64_t>(argRanges[0].umin().getZExtValue())
                          : argRanges[0].smin().getSExtValue();
  int64_t hi = inUnsigned ? static_cast<int64_t>(argRanges[0].umax().getZExtValue())
                          : argRanges[0].smax().getSExtValue();
  Type outElem = getRes().getType();
  if (auto st = dyn_cast<ShapedType>(outElem))
    outElem = st.getElementType();
  int64_t dstMin = outElem.isUnsignedInteger()
                       ? 0
                       : (bw == 64 ? INT64_MIN : -(int64_t(1) << (bw - 1)));
  int64_t dstMax = outElem.isUnsignedInteger()
                       ? (bw >= 63 ? INT64_MAX : ((int64_t(1) << bw) - 1))
                       : (bw == 64 ? INT64_MAX : ((int64_t(1) << (bw - 1)) - 1));
  if (lo >= dstMin && hi <= dstMax && hi >= lo) {
    setResultRanges(getRes(), makeSignedUnsignedRange(bw, lo, hi));
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void BinaryOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                                 SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64 || argRanges.size() < 2 ||
      argRanges[0].smin().getBitWidth() != bw ||
      argRanges[1].smin().getBitWidth() != bw) {
    if (bw > 0 && bw <= 64)
      setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
    return;
  }
  StringRef k = getKind();
  if (k == "and" && bw < 63) {
    uint64_t hi = std::min(argRanges[0].umax().getZExtValue(),
                           argRanges[1].umax().getZExtValue());
    uint64_t maxPos = (uint64_t(1) << (bw - 1)) - 1;
    if (hi <= maxPos) {
      setResultRanges(getRes(),
                      makeSignedUnsignedRange(bw, 0, static_cast<int64_t>(hi)));
      return;
    }
  }
  if (k == "shr" && bw < 63 && !argRanges[1].smin().isNegative()) {
    uint64_t shLo = argRanges[1].umin().getZExtValue();
    if (shLo > 0 && shLo < bw) {
      Type lElem = getLhs().getType();
      if (auto st = dyn_cast<ShapedType>(lElem))
        lElem = st.getElementType();
      if (lElem.isUnsignedInteger()) {
        uint64_t hi = argRanges[0].umax().getZExtValue() >> shLo;
        setResultRanges(getRes(),
                        makeSignedUnsignedRange(bw, 0, static_cast<int64_t>(hi)));
        return;
      }
    }
  }
  if ((k == "add" || k == "sub" || k == "mul") && bw <= 32) {
    int64_t lLo = argRanges[0].smin().getSExtValue();
    int64_t lHi = argRanges[0].smax().getSExtValue();
    int64_t rLo = argRanges[1].smin().getSExtValue();
    int64_t rHi = argRanges[1].smax().getSExtValue();
    int64_t cLo = 0, cHi = 0;
    if (k == "add") {
      cLo = lLo + rLo;
      cHi = lHi + rHi;
    } else if (k == "sub") {
      cLo = lLo - rHi;
      cHi = lHi - rLo;
    } else {
      int64_t p1 = lLo * rLo, p2 = lLo * rHi, p3 = lHi * rLo, p4 = lHi * rHi;
      cLo = std::min({p1, p2, p3, p4});
      cHi = std::max({p1, p2, p3, p4});
    }
    int64_t minS = -(int64_t(1) << (bw - 1));
    int64_t maxS = (int64_t(1) << (bw - 1)) - 1;
    if (cLo >= minS && cHi <= maxS && cHi >= cLo) {
      setResultRanges(getRes(), makeSignedUnsignedRange(bw, cLo, cHi));
      return;
    }
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void MaterializeOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                                      SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  if (!argRanges.empty() && argRanges[0].smin().getBitWidth() == bw) {
    setResultRanges(getRes(), argRanges[0]);
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void ReshapeOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                                  SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  if (!argRanges.empty() && argRanges[0].smin().getBitWidth() == bw) {
    setResultRanges(getRes(), argRanges[0]);
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void AdmitOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                                SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  Type eTy = getRes().getType();
  if (auto st = dyn_cast<ShapedType>(eTy))
    eTy = st.getElementType();
  if (eTy.isUnsignedInteger() && bw < 63) {
    setResultRanges(getRes(),
                    makeSignedUnsignedRange(bw, 0, (int64_t(1) << bw) - 1));
    return;
  }
  if (eTy.isSignedInteger() && bw <= 63) {
    setResultRanges(getRes(),
                    makeSignedUnsignedRange(bw, -(int64_t(1) << (bw - 1)),
                                            (int64_t(1) << (bw - 1)) - 1));
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void FieldOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                                SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  if (auto bounds = tab::parseWeftElementIntRange(getOutType())) {
    setResultRanges(getRes(),
                    makeSignedUnsignedRange(bw, bounds->first, bounds->second));
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void TileDialect::initialize() {
  getContext()->getOrLoadDialect<mlir::arith::ArithDialect>();
  addOperations<
#define GET_OP_LIST
#include "tilelang_weft/levels/algorithm/tile/Ops.cpp.inc"
      >();
  ForOp::attachInterface<ForIndexedRegionModel>(*getContext());
  LevelOp::attachInterface<LevelIndexedRegionModel>(*getContext());
  SliceOp::attachInterface<SliceAddressModel>(*getContext());
  SubviewOp::attachInterface<SubviewAddressModel>(*getContext());
  SubviewOp::attachInterface<SubviewTiledAccessModel>(*getContext());
  AdmitOp::attachInterface<AdmitTiledAccessModel>(*getContext());
  CommitOp::attachInterface<CommitTiledAccessModel>(*getContext());
  PtrLoadOp::attachInterface<PtrAddressModel<PtrLoadOp>>(*getContext());
  PtrLoadOp::attachInterface<PtrTiledAccessModel<PtrLoadOp>>(*getContext());
  PtrStoreOp::attachInterface<PtrAddressModel<PtrStoreOp>>(*getContext());
  PtrStoreOp::attachInterface<PtrTiledAccessModel<PtrStoreOp>>(*getContext());
}
} // namespace tilelang_weft::tile
