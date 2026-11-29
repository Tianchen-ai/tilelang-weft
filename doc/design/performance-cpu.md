# Execution Node (`levels/execution/cpu`) Performance Hypotheses & Unitful Cost Models

## Scope & Ownership

`levels/execution/cpu` lowers canonical tile programs (`tile@canonical`) through `["formed", "decided", "tasked"]` and owns three orthogonal `DecisionFamily`s:

1. `levels/execution/cpu::work-partition` (`decideAt = "cpu@formed"`, `materializeAt = "cpu@decided"`)
2. `levels/execution/cpu::tile-blocking` (`decideAt = "cpu@formed"`, `materializeAt = "cpu@decided"`)
3. `levels/execution/cpu::contraction-engine` (`decideAt = "cpu@decided"`, `materializeAt = "cpu@tasked"`)

Every cost term carries an explicit physical unit (`ns`, `B`, `B/ns`, `ops`, `ops/ns`, `1`) backed by calibrated `version: "2.0.0"` machine facts in `exits/weft/capabilities/<profile>.calibration.json`.

---

## 1. `levels/execution/cpu::work-partition`

- **Hypothesis**: Multi-core OpenMP dispatch speeds up large cohort grids up to shared memory bandwidth saturation (`read_mt_shared_bw`), whereas sub-millisecond or tiny kernels (`M=1, N=256`) suffer slowdown when `barrier_dispatch_ns` (`2.8–11.8 us` on RISC-V SoCs) exceeds serial execution latency.
- **Candidate Space**: `(threads P, grain G, axis)` across `{1, P_half, P_max}` and static grains `{1, 2, 4, 8, 16, 32, 64, W}`, honoring author-specified `cpu_num_threads` / explicit `grain` via `action = "preserved"` and exposing native tuning rows for multi-row measurement (`row_dispatch`).
- **Unitful Formula (`ns`)**:
  - Wave critical path: $N_{\text{tasks}} = \lceil W/G \rceil$, $P_{\text{act}} = \min(P, N_{\text{tasks}})$, $N_{\text{waves}} = \lceil N_{\text{tasks}} / P \rceil$, $W_{\text{crit}} = (N_{\text{waves}}-1)G + \min(G, \max(1, W - (N_{\text{waves}}-1)PG))$.
  - Synchronization: $T_{\text{sync}} = 0$ if $P = 1$, else $\texttt{barrier\_dispatch\_ns} + 0.05 N_{\text{waves}} \texttt{omp\_barrier\_ns}$.
  - Multi-worker shared bandwidth (`1 <= P_act <= homogeneous_cores`): linear interpolation between `read_1_shared_bw` and `read_mt_shared_bw`.
  - Total latency: $T_{\text{total}} = T_{\text{sync}} + \max(T_{\text{core}}, T_{\text{dram}}) + 0.5\min(T_{\text{core}}, T_{\text{dram}})$, with `ProvenInterval` (`scope = "full_call"`, `comparison = "work_partition"`) eliminating multi-threaded candidates whose `barrier_dispatch_ns` lower bound exceeds the serial upper bound.

---

## 2. `levels/execution/cpu::tile-blocking`

- **Hypothesis**: Optimal macro-tile blocking `(BM, BN, BK)` maximizes inner register micro-tile `(MR, NR)` FMA reuse while keeping inner streaming panels $F_{\text{L1}} = BM\cdot BK\cdot b_A + BK\cdot BN\cdot b_B + MR\cdot NR\cdot b_C \le 0.80 \cdot \texttt{l1d\_bytes}$ (`32 KiB` on SpacemiT K1 vs `64 KiB` on SG2044/K3/V100 vs `48 KiB` + high-BW L2 on `x86-1t`).
- **Candidate Space**: `(BM, BN, BK)` aligned to GGML super-blocks (`32`, `64`, `128`, `256`) and hardware matrix tile multiples (`4x8x8` / `8x8x8`), honoring explicit legal author tiles as `action = "preserved"`.
- **Unitful Formula (`ns`)**: Two-level hierarchy over register micro-tile `(MR, NR)` bounded by $0.5 \cdot \texttt{vector\_registers}$, L1/L2/DRAM inner panel streaming (`read_1_private_bw`, `read_1_mid_bw`, `read_1_shared_bw`), cold compulsory traffic, K-split accumulator traffic, and output writeback (`write_1_shared_bw`).

---

## 3. `levels/execution/cpu::contraction-engine`

- **Hypothesis**: Hardware matrix/widening engines (`spacemit-ime1-i8` on K1 `[0..3]`, `spacemit-ime2-i4`/`spacemit-ime2-i8` on K3 A100 `[8..15]`, `rvv-zvfbfwma` on V100, `x86-avx-vnni` / `onednn-brgemm-f32` on x86, and range-proven `rvv-i16-narrow-acc` on RVV) outperform generic widening/FP32 FMA whenever legal on the target profile and operand ranges.
- **Legality & Proofs**:
  - `rvv-i16-narrow-acc` is admitted iff `IntegerRangeContext` proves $\sum_{k=0}^{G_k-1} w_k x_k \in [-32768, 32767]$.
  - `spacemit-ime1-i8` is admitted iff `spacemit-ime1` is active on cores `[0..3]`.
  - `spacemit-ime2-i4` / `spacemit-ime2-i8` are admitted iff `spacemit-ime2` is active on AI cores `[8..15]`; for `i8`-unpacked 4-bit weights, the realizer synthesizes exact high/low nibble decomposition and zero-point compensation.
- **Unitful Formula (`ns`)**: Delegates per-tile microkernel latency (`ns`) and effective throughput (`ops/ns`) to `CostContext::local("exits/weft::ukernel-throughput")` and scales by active cohort tile count $N_{\text{tiles}} / P_{\text{act}}$.
