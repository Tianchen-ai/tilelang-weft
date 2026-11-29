#include "Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/Support/JSON.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/ContainerTypeParse.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/ViewAlias.h"
#include <algorithm>

#include "Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

namespace tilelang_weft::weft {
namespace {
using namespace compilerinfra;
using namespace mlir;
namespace tab = tilelang_weft::abi::tile;

std::optional<int64_t> tryTaskConstInt(Value v) {
  if (!v)
    return std::nullopt;
  if (auto c = v.getDefiningOp<TaskConstOp>()) {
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

ConstantIntRanges makeTaskRange(unsigned bw, int64_t lo, int64_t hi) {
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

struct TaskKernelIndexedRegionModel
    : public IndexedRegionOpInterface::ExternalModel<
          TaskKernelIndexedRegionModel, TaskKernelOp> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   RegionIndexBounds &out) const {
    auto tk = cast<TaskKernelOp>(op);
    if (arg.getOwner() != &tk.getBody().front())
      return failure();
    unsigned idx = arg.getArgNumber();
    ArrayRef<Attribute> names = tk.getArgNames().getValue();
    if (idx >= names.size())
      return failure();
    StringRef argName = cast<StringAttr>(names[idx]).getValue();
    if (!argName.starts_with("__triton_pid_"))
      return failure();
    unsigned pidAxis = 0;
    if (argName.drop_front(llvm::StringRef("__triton_pid_").size())
            .getAsInteger(10, pidAxis))
      return failure();
    auto prog = tk->getParentOfType<ProgramOp>();
    if (!prog)
      return failure();
    auto parsed = llvm::json::parse(prog.getGridJson());
    if (!parsed || !parsed->getAsArray())
      return failure();
    const llvm::json::Array &gridArr = *parsed->getAsArray();
    if (pidAxis >= gridArr.size())
      return failure();
    if (auto cstGrid = gridArr[pidAxis].getAsInteger();
        cstGrid && *cstGrid > 0) {
      out.staticLower = 0;
      out.staticUpperExclusive = *cstGrid;
      out.staticStep = 1;
      return success();
    }
    return failure();
  }
};

struct TaskForIndexedRegionModel
    : public IndexedRegionOpInterface::ExternalModel<TaskForIndexedRegionModel,
                                                     TaskForOp> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   RegionIndexBounds &out) const {
    auto loop = cast<TaskForOp>(op);
    if (arg.getOwner() != &loop.getBody().front() || arg.getArgNumber() != 0)
      return failure();
    if (auto cLb = tryTaskConstInt(loop.getLb()))
      out.staticLower = *cLb;
    else
      out.dynamicLower = loop.getLb();
    if (auto cUb = tryTaskConstInt(loop.getUb()))
      out.staticUpperExclusive = *cUb;
    else
      out.dynamicUpperExclusive = loop.getUb();
    if (auto cSt = tryTaskConstInt(loop.getStep()))
      out.staticStep = *cSt;
    else
      out.dynamicStep = loop.getStep();
    return success();
  }
};

struct TaskLevelIndexedRegionModel
    : public IndexedRegionOpInterface::ExternalModel<
          TaskLevelIndexedRegionModel, TaskLevelOp> {
  LogicalResult getRegionArgBounds(Operation *op, BlockArgument arg,
                                   RegionIndexBounds &out) const {
    auto lvl = cast<TaskLevelOp>(op);
    Block *owner = arg.getOwner();
    if ((owner != &lvl.getStagedRegion().front() &&
         owner != &lvl.getBodyRegion().front()) ||
        arg.getArgNumber() != 0)
      return failure();
    out.staticLower = 0;
    out.staticStep = 1;
    if (auto dom = lvl.getDomain().getDefiningOp<TaskDomainOp>()) {
      auto cExt = tryTaskConstInt(dom.getExtent());
      auto cPart = tryTaskConstInt(dom.getPart());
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

LogicalResult resolveContainerAddressAndStrides(
    Value handle, StringRef fallbackTypeStr,
    SmallVectorImpl<int64_t> &activeStrides, LinearAddressDescriptor &out,
    unsigned depth = 0) {
  if (!handle || depth > 16)
    return failure();
  if (auto sub = handle.getDefiningOp<TaskSubviewOp>()) {
    if (failed(resolveContainerAddressAndStrides(
            sub.getSlice(), sub.getInSliceType(), activeStrides, out,
            depth + 1)))
      return failure();
    ArrayRef<int64_t> sOffs = sub.getStaticOffsets();
    unsigned dynIdx = 0;
    for (size_t d = 0; d < sOffs.size() && d < activeStrides.size(); ++d) {
      if (sOffs[d] == -1) {
        if (dynIdx >= sub.getDynOperands().size())
          return failure();
        out.coordinates.push_back(sub.getDynOperands()[dynIdx++]);
        out.staticStrides.push_back(activeStrides[d]);
      } else if (sOffs[d] > 0) {
        if (activeStrides[d] == ShapedType::kDynamic)
          return failure();
        out.constantOffset += sOffs[d] * activeStrides[d];
      }
    }
    return success();
  }
  if (auto sl = handle.getDefiningOp<TaskSliceOp>()) {
    SmallVector<int64_t, 4> parentStrides;
    if (failed(resolveContainerAddressAndStrides(
            sl.getView(), sl.getViewType(), parentStrides, out, depth + 1)))
      return failure();
    ArrayRef<Attribute> sels = sl.getSelectors().getValue();
    unsigned idxPos = 0;
    activeStrides.clear();
    for (size_t d = 0; d < sels.size() && d < parentStrides.size(); ++d) {
      StringRef sel = cast<StringAttr>(sels[d]).getValue();
      if (sel == "index") {
        if (idxPos >= sl.getIndices().size())
          return failure();
        out.coordinates.push_back(sl.getIndices()[idxPos++]);
        out.staticStrides.push_back(parentStrides[d]);
      } else if (sel == "domain" || sel == "group_index") {
        if (idxPos >= sl.getIndices().size())
          return failure();
        // Domain / group_index partitions step across the parent axis!
        idxPos++;
        if (sel == "domain")
          activeStrides.push_back(parentStrides[d]);
      } else {
        activeStrides.push_back(parentStrides[d]);
      }
    }
    return success();
  }
  if (auto fld = handle.getDefiningOp<TaskFieldOp>()) {
    return resolveContainerAddressAndStrides(fld.getOwner(), fld.getInType(),
                                             activeStrides, out, depth + 1);
  }
  out.baseContainer = handle;
  out.constantOffset = 0;
  SmallVector<int64_t, 4> rootShape;
  StringRef tyStr = fallbackTypeStr;
  if (auto bv = handle.getDefiningOp<TaskBindViewOp>())
    tyStr = bv.getViewType();
  if (!tab::parseWeftContainerShape(tyStr, rootShape))
    return failure();
  tab::computeRowMajorStrides(rootShape, activeStrides, ShapedType::kDynamic);
  return success();
}

struct TaskSliceAddressModel
    : public AddressOpInterface::ExternalModel<TaskSliceAddressModel,
                                               TaskSliceOp> {
  LogicalResult getLinearAddress(Operation *op,
                                 LinearAddressDescriptor &out) const {
    auto sl = cast<TaskSliceOp>(op);
    SmallVector<int64_t, 4> remStrides;
    return resolveContainerAddressAndStrides(
        sl.getRes(), sl.getSliceType(), remStrides, out, 0);
  }
};

struct TaskSubviewHelper {
  static LogicalResult fillAddress(TaskSubviewOp sub,
                                   LinearAddressDescriptor &out) {
    SmallVector<int64_t, 4> remStrides;
    return resolveContainerAddressAndStrides(
        sub.getRes(), sub.getOutSliceType(), remStrides, out, 0);
  }

  static LogicalResult fillAxes(TaskSubviewOp sub,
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

struct TaskSubviewAddressModel
    : public AddressOpInterface::ExternalModel<TaskSubviewAddressModel,
                                               TaskSubviewOp> {
  LogicalResult getLinearAddress(Operation *op,
                                 LinearAddressDescriptor &out) const {
    return TaskSubviewHelper::fillAddress(cast<TaskSubviewOp>(op), out);
  }
};

struct TaskSubviewTiledAccessModel
    : public TiledAccessOpInterface::ExternalModel<TaskSubviewTiledAccessModel,
                                                   TaskSubviewOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &out) const {
    return TaskSubviewHelper::fillAxes(cast<TaskSubviewOp>(op), out);
  }
};

struct TaskAdmitTiledAccessModel
    : public TiledAccessOpInterface::ExternalModel<TaskAdmitTiledAccessModel,
                                                   TaskAdmitOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &out) const {
    auto adm = cast<TaskAdmitOp>(op);
    if (auto sub = adm.getSlice().getDefiningOp<TaskSubviewOp>())
      return TaskSubviewHelper::fillAxes(sub, out);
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

struct TaskCommitTiledAccessModel
    : public TiledAccessOpInterface::ExternalModel<TaskCommitTiledAccessModel,
                                                   TaskCommitOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &out) const {
    auto com = cast<TaskCommitOp>(op);
    if (auto sub = com.getSlice().getDefiningOp<TaskSubviewOp>())
      return TaskSubviewHelper::fillAxes(sub, out);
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
struct TaskPtrAddressModel
    : public AddressOpInterface::ExternalModel<
          TaskPtrAddressModel<ConcretePtrOp>, ConcretePtrOp> {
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
struct TaskPtrTiledAccessModel
    : public TiledAccessOpInterface::ExternalModel<
          TaskPtrTiledAccessModel<ConcretePtrOp>, ConcretePtrOp> {
  LogicalResult getAccessedAxes(Operation *op,
                                SmallVectorImpl<AccessAxis> &out) const {
    auto pop = cast<ConcretePtrOp>(op);
    AccessAxis ax;
    ax.container = pop.getPtr();
    ax.containerDim = 0;
    Value origin = tab::traceMemoryOrigin(pop.getPtr());
    if (auto la =
            origin ? origin.getDefiningOp<TaskLocalAllocOp>() : TaskLocalAllocOp{})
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

template <typename ConcreteContractOp>
struct WeftContractOpModel
    : public ContractOpInterface::ExternalModel<
          WeftContractOpModel<ConcreteContractOp>, ConcreteContractOp> {
  Type getAccumulatorType(Operation *op) const {
    return cast<ConcreteContractOp>(op).getAccumulatorType();
  }
};

} // namespace

void TaskLocalShapeOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                                         SetIntRangeFn setResultRanges) {
  if (!argRanges.empty())
    setResultRanges(getRes(), argRanges[0]);
}

void TaskCeilDivUiOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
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

void TaskExtentOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                                     SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  SmallVector<int64_t, 4> shape;
  int64_t ax = getAxis();
  if (tab::parseWeftContainerShape(getHandleType(), shape) && ax >= 0 &&
      static_cast<size_t>(ax) < shape.size() && shape[ax] > 0) {
    setResultRanges(getRes(), makeTaskRange(bw, shape[ax], shape[ax]));
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void TaskConstOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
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
    setResultRanges(getRes(), makeTaskRange(bw, sval, sval));
    return;
  }
  setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void TaskKernelOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                                     SetIntRangeFn setResultRanges) {
  if (getBody().empty())
    return;
  Block &blk = getBody().front();
  auto prog = (*this)->getParentOfType<ProgramOp>();
  std::optional<llvm::json::Array> gridArr;
  if (prog) {
    if (auto parsed = llvm::json::parse(prog.getGridJson()))
      if (auto *arr = parsed->getAsArray())
        gridArr = *arr;
  }
  ArrayRef<Attribute> names = getArgNames().getValue();
  for (BlockArgument arg : blk.getArguments()) {
    unsigned bw = ConstantIntRanges::getStorageBitwidth(arg.getType());
    if (bw == 0 || bw > 64)
      continue;
    unsigned idx = arg.getArgNumber();
    if (idx < names.size()) {
      StringRef argName = cast<StringAttr>(names[idx]).getValue();
      unsigned pidAxis = 0;
      if (argName.starts_with("__triton_pid_") &&
          !argName.drop_front(llvm::StringRef("__triton_pid_").size())
               .getAsInteger(10, pidAxis) &&
          gridArr && pidAxis < gridArr->size()) {
        if (auto cstGrid = (*gridArr)[pidAxis].getAsInteger();
            cstGrid && *cstGrid > 0) {
          setResultRanges(arg, makeTaskRange(bw, 0, *cstGrid - 1));
          continue;
        }
      }
    }
    setResultRanges(arg, ConstantIntRanges::maxRange(bw));
  }
}

void TaskForOp::inferResultRanges(ArrayRef<ConstantIntRanges> argRanges,
                                  SetIntRangeFn setResultRanges) {
  for (Value res : getResults()) {
    unsigned bw = ConstantIntRanges::getStorageBitwidth(res.getType());
    if (bw > 0 && bw <= 64)
      setResultRanges(res, ConstantIntRanges::maxRange(bw));
  }
  if (getBody().empty() || getBody().front().getNumArguments() == 0)
    return;
  BlockArgument iv = getBody().front().getArgument(0);
  unsigned bw = ConstantIntRanges::getStorageBitwidth(iv.getType());
  if (bw == 0 || bw > 64)
    return;
  auto cLb = tryTaskConstInt(getLb());
  auto cUb = tryTaskConstInt(getUb());
  if (cLb && cUb && *cLb >= 0 && *cUb > *cLb) {
    setResultRanges(iv, makeTaskRange(bw, *cLb, *cUb - 1));
    return;
  }
  if (argRanges.size() >= 2 && !argRanges[0].smin().isNegative() &&
      argRanges[1].smax().sgt(argRanges[0].smin())) {
    APInt lo = argRanges[0].smin();
    APInt hi = argRanges[1].smax() - APInt(bw, 1);
    if (!hi.slt(lo)) {
      setResultRanges(
          iv, ConstantIntRanges::fromSigned(lo, hi).intersection(
                  ConstantIntRanges::fromUnsigned(lo, hi)));
      return;
    }
  }
  setResultRanges(iv, ConstantIntRanges::maxRange(bw));
}

void TaskLevelOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                                    SetIntRangeFn setResultRanges) {
  for (Value res : getResults()) {
    unsigned bw = ConstantIntRanges::getStorageBitwidth(res.getType());
    if (bw > 0 && bw <= 64)
      setResultRanges(res, ConstantIntRanges::maxRange(bw));
  }
  std::optional<int64_t> ub;
  if (auto dom = getDomain().getDefiningOp<TaskDomainOp>()) {
    auto cExt = tryTaskConstInt(dom.getExtent());
    auto cPart = tryTaskConstInt(dom.getPart());
    if (cExt && cPart && *cExt > 0 && *cPart > 0)
      ub = (*cExt + *cPart - 1) / *cPart;
  }
  for (Region *reg : {&getStagedRegion(), &getBodyRegion()}) {
    if (reg->empty() || reg->front().getNumArguments() == 0)
      continue;
    BlockArgument pt = reg->front().getArgument(0);
    unsigned bw = ConstantIntRanges::getStorageBitwidth(pt.getType());
    if (bw > 0 && bw <= 64) {
      if (ub && *ub > 0)
        setResultRanges(pt, makeTaskRange(bw, 0, *ub - 1));
      else
        setResultRanges(pt, ConstantIntRanges::maxRange(bw));
    }
  }
}

void TaskIotaOp::inferResultRanges(ArrayRef<ConstantIntRanges>,
                                   SetIntRangeFn setResultRanges) {
  unsigned bw = ConstantIntRanges::getStorageBitwidth(getRes().getType());
  if (bw == 0 || bw > 64)
    return;
  int64_t s = getStart();
  int64_t e = getEnd();
  if (e > s)
    setResultRanges(getRes(), makeTaskRange(bw, s, e - 1));
  else
    setResultRanges(getRes(), ConstantIntRanges::maxRange(bw));
}

void WeftHostDialect::initialize() {
  getContext()->getOrLoadDialect<mlir::arith::ArithDialect>();
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
  TaskKernelOp::attachInterface<TaskKernelIndexedRegionModel>(*getContext());
  TaskForOp::attachInterface<TaskForIndexedRegionModel>(*getContext());
  TaskLevelOp::attachInterface<TaskLevelIndexedRegionModel>(*getContext());
  TaskSliceOp::attachInterface<TaskSliceAddressModel>(*getContext());
  TaskSubviewOp::attachInterface<TaskSubviewAddressModel>(*getContext());
  TaskSubviewOp::attachInterface<TaskSubviewTiledAccessModel>(*getContext());
  TaskAdmitOp::attachInterface<TaskAdmitTiledAccessModel>(*getContext());
  TaskCommitOp::attachInterface<TaskCommitTiledAccessModel>(*getContext());
  TaskPtrLoadOp::attachInterface<TaskPtrAddressModel<TaskPtrLoadOp>>(
      *getContext());
  TaskPtrLoadOp::attachInterface<TaskPtrTiledAccessModel<TaskPtrLoadOp>>(
      *getContext());
  TaskPtrStoreOp::attachInterface<TaskPtrAddressModel<TaskPtrStoreOp>>(
      *getContext());
  TaskPtrStoreOp::attachInterface<TaskPtrTiledAccessModel<TaskPtrStoreOp>>(
      *getContext());
  TaskContractOp::attachInterface<WeftContractOpModel<TaskContractOp>>(
      *getContext());
  TaskDotOp::attachInterface<WeftContractOpModel<TaskDotOp>>(*getContext());
}
} // namespace tilelang_weft::weft

namespace CI_UNIT_NAMESPACE {
void registerWeftDialect(mlir::DialectRegistry &registry) {
  registry.insert<tilelang_weft::weft::WeftHostDialect,
                  mlir::arith::ArithDialect>();
}
} // namespace CI_UNIT_NAMESPACE
