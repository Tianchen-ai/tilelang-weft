# Weft Exit (`exits/weft`) Local Estimators, Proofs, & Contracts

## Scope & Ownership

`exits/weft` attaches at `supply@allocated` (`["bound", "legal", "realized", "callable"]`) and provides:

1. **Exit Local Estimators (`exits/weft/cost/`)**:
   - `exits/weft::ukernel-throughput` (`family = "levels/execution/cpu::contraction-engine"`, `scope = "microkernel_tile"`)
   - `exits/weft::vector-schedule-cost` (`family = "levels/storage/supply::vector-schedule"`, `scope = "vector_loop_tile"`)
2. **Exit-Aware Vector Enumeration Strategy (`exits/weft/decisions/`)**:
   - `exits/weft::weft-vector-enumerate` (`family = "levels/storage/supply::vector-schedule"`)
3. **`TypedContract`s (`exits/weft/ir/Contracts.cpp`)**:
   - Typed contracts with `knownTargetAlignment`, `ContractOpInterface`, `EffectMask::None`, and target feature preconditions (`spacemit-ime1`, `spacemit-ime2`, `zvfbfwma`, `avx_vnni`, `weft_brgemm_f32`) covering both `tl_weft.task_contract` and `tl_weft.task_dot` (`legacy_string_contracts == 0`).
4. **Conservative `Proofs.h` (`0.5.3+`) Consumption (`exits/weft/transforms/ProofsAndAddresses.cpp` & `emit/Exit.cpp`)**:
   - Per-op `proveNarrowAddress(addressOp, opts, &ranges)` (`32`-bit index fast-path only when proven non-wrapping `< 2^31`, else conservative `64`-bit `i64` host/task indexing).
   - Per-op `proveTailAccess(accessOp, &ranges)` (`ExactInBounds` / `PaddedSafe` vs `MaskedSafe` vs conservative `Unproven` `vsetvli`/masked tail emission).
   - Zero `PrintRule::custom` (`custom_print_rules == 0`).
