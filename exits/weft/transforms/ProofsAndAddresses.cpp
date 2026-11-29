#include "../ir/Dialect.h"
#include "compilerinfra/Proofs.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tw = tilelang_weft::weft;

namespace {

struct ProofsAndAddressesPass
    : public PassWrapper<ProofsAndAddressesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProofsAndAddressesPass)

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    mod.walk([&](tw::TaskKernelOp kernel) {
      IntegerRangeContext ranges(kernel);
      AddressProof addrProof = proveNarrowAddress(kernel, {}, &ranges);
      OpBuilder b(kernel.getContext());
      kernel->setAttr("tl_weft.addr_bits",
                      b.getI32IntegerAttr(addrProof.proven ? 32 : 64));

      kernel.walk([&](tw::TaskSubviewOp sub) {
        TailProof tail = proveTailAccess(sub.getOperation(), &ranges);
        StringRef tag = "conservative_predicated";
        if (tail.proven) {
          if (tail.kind == TailKind::ExactInBounds)
            tag = "exact_in_bounds";
          else if (tail.kind == TailKind::PaddedSafe)
            tag = "padded_safe";
          else if (tail.kind == TailKind::MaskedSafe)
            tag = "masked_safe";
        }
        sub->setAttr("tl_weft.tail_proof", b.getStringAttr(tag));
      });
    });
  }
};

} // namespace

void addProofsAndAddressesPass(OpPassManager &pm) {
  pm.addPass(std::make_unique<ProofsAndAddressesPass>());
}

} // namespace CI_UNIT_NAMESPACE
