# Storage Node (`levels/storage/supply`) Performance Hypotheses & Unitful Cost Models

## Scope & Ownership

`levels/storage/supply` lowers `cpu@tasked` through `["formed", "staged", "allocated"]` and owns three orthogonal `DecisionFamily`s plus disjoint-scope Arena liveness allocation:

1. `levels/storage/supply::panel-residency` (`decideAt = "supply@formed"`, `materializeAt = "supply@staged"`)
2. `levels/storage/supply::software-pipeline` (`decideAt = "supply@staged"`, `materializeAt = "supply@allocated"`)
3. `levels/storage/supply::vector-schedule` (`decideAt = "supply@staged"`, `materializeAt = "supply@allocated"`, enumerated by `exits/weft::weft-vector-enumerate` and scored via `exits/weft::vector-schedule-cost`)

---

## 1. `levels/storage/supply::panel-residency`

- **Hypothesis**: Weight panel packing (`packed-l1-panel`, `packed-l2-panel`) amortizes bit-unpacking and DRAM reads across $R_M = \lceil M / \min(M, BM) \rceil$ row tiles during prefill ($M > 1$), whereas single-token decode ($M = 1 \implies R_M - 1 = 0$) achieves strictly lower latency with `streaming-direct` (dense) or `hoist-act-q8` (quantized $N > BN$) without paying non-reused `panel_pack_bw` writes.
- **Safety Proof (`proveValueReplay`)**: Hoisting activation quantization (`hoist-act-q8`, `packed-l1-panel`, `packed-l2-panel`) is verified via `compilerinfra::proveValueReplay` (`MemoryEffectOpInterface` + `AliasAnalysis` across intervening ops and loop backedges). Any intervening alias/clobber write rejects hoisting in `verifyCandidate`.
- **Unitful Formula (`ns`)**: Compares `streaming-direct` ($R_N C_{\text{act}} + R_M C_{\text{unpack}}$) against `hoist-act-q8` ($C_{\text{act}}$ once) and `packed-l1-panel` / `packed-l2-panel` ($C_{\text{unpack}} + B_{\text{pack}}/\texttt{panel\_pack\_bw}$ once + $R_M B_{\text{pack}} / BW_{\text{L1/L2}}$) with **zero shape hardcoding**.

---

## 2. `levels/storage/supply::software-pipeline`

- **Hypothesis**: Multi-stage software pipelining ($S \in \{2, 3, 4\}$) overlaps memory admission/unpacking ($T_{\text{mem,step}}$) with FMA/MAC execution ($T_{\text{comp,step}}$) up to $0.75 \cdot \texttt{l1d\_bytes}$ and architectural `vector_registers` (`32` on RVV, `16` on AVX2 x86).
- **Candidate Space & Preservation**: $S \in \{1, 2, 3, 4\}$; explicit legal `T.Pipelined(num_stages=k)` annotations are validated and honored as `action = "preserved"`.
- **Unitful Formula (`ns`)**: $T(S) = (S-1)(T_{\text{comp}} + T_{\text{mem}}) + (K_{\text{iters}} - (S-1))\big(\max(T_{\text{comp}}, T_{\text{mem}}) + \frac{1}{S}\min(T_{\text{comp}}, T_{\text{mem}}) + \frac{4S}{\texttt{alu\_bitextract\_ops\_per\_ns}}\big)$.

---

## 3. `levels/storage/supply::vector-schedule`

- **Hypothesis**: Jointly selecting RVV/SIMD `(lmul, unroll, lut_mode, outline)` hides FMA pipeline latency and amortizes `vsetvli` overhead while respecting `live_groups * lmul <= vector_registers`, `VLEN=128` gather capacity on `sg2044`, and avoiding the quadratic `vrgather` latency cliff on `VLEN=1024` `k3-a100` (`78.7 ns` at `m1` -> `5,025.9 ns` at `m8` vs `4.92 ns` `l1_indexed_load_ns`).
- **Architecture**: Structural `CostModel` in `levels/storage/supply/cost/VectorScheduleCost.cpp` invokes `CostContext::local("exits/weft::vector-schedule-cost")`; exit-aware `Strategy` `exits/weft::weft-vector-enumerate` enumerates target-legal schedules.
