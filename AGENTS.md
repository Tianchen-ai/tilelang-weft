# TileLang-Weft 2.0 (`tilelang_weft` on `compiler-infra 0.6.0`)

## Product Tree & Unit Ownership

- `frontend/python`: Pure-Python AST importer (`importer:root_ir`) and `tilelang` Python package (`import tilelang`, `import tilelang.language as T`, `tilelang.weft`).
- `levels/algorithm/tile` (`@imported` -> `@canonical`): Typed tile dataflow, composite encodings, and `SemanticReference` numerical contracts.
- `levels/execution/cpu` (`@formed` -> `@decided` -> `@tasked`): Homogeneous multi-core task partitioning, tile blocking, and contraction topology selection.
- `levels/storage/supply` (`@formed` -> `@staged` -> `@allocated`): Panel residency, hoisted preparations, software pipelining, and bounded thread-local arena storage.
- `exits/weft` (`@bound` -> `@legal` -> `@realized` -> `@callable`): `TypedContract` verification, `Proofs.h` address/tail proofs, and `PrintRule::local` emission of `task.weftir` + C11 OpenMP `host.c` + ABI JSON manifest.
- `runtime/{tile,cpu,weft}`: Tensor/view geometry binding, 5-RISC-V + x86 capability/calibration discovery, and `weft-core 0.2.0` (`RTLD_LOCAL`) native artifact compilation and execution.

## Representation & Optimization Discipline

1. Never branch on operator names, function names, benchmark IDs, or hardcoded `(M, N, K)` shapes.
2. Register multi-choice transformations as `DecisionFamily`s paired with unitful `CostModel`s in `<unit>/cost/`.
3. Publish cross-unit schemas strictly under `<unit>/abi/*.h`; never reverse-link `runtime/*` from compile units.
4. Emit terminal artifacts exclusively through `PrintRule::local`, `PrintRule::format`, or `PrintRule::regionFormat` (`custom_print_rules == 0`) and declare `TypedContract`s on all target implementations (`legacy_string_contracts == 0`).
5. Use `compilerinfra-dev` (`layout`, `inspect`, `derive`, `compare`, `explain`, `measure`, `model-accuracy`, `adopt`, `revert`) for all closed-loop performance iterations.
