"""Explicit backend registry and compile-state binding (`tilelang.backend`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .. import tvm

_VALID_PARALLEL_MODELS = frozenset({"cooperative", "independent_values"})


@dataclass(frozen=True)
class ExecutionBackendSpec:
    name: str
    enable_host_codegen: bool = True


@dataclass(frozen=True)
class ComponentSpec:
    name: str


@dataclass(frozen=True)
class PipelineSpec:
    name: str


@dataclass(frozen=True)
class BackendSpec:
    name: str
    target_kinds: tuple[str, ...]
    execution_backends: tuple[ExecutionBackendSpec, ...]
    callbacks: dict[str, Callable[..., Any]] = field(default_factory=dict)
    supports_target: Callable[[tvm.Target], bool] | None = None
    parallel_iteration_model: str = "cooperative"
    pipeline: PipelineSpec = field(default_factory=lambda: PipelineSpec("default"))
    device_codegen_resolver: Callable[[tvm.Target], ComponentSpec] | None = None

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for spec in self.execution_backends:
            if spec.name in seen:
                raise ValueError(f"Execution backend names must be unique in {self.name!r}: duplicate {spec.name!r}")
            seen.add(spec.name)
        if self.parallel_iteration_model not in _VALID_PARALLEL_MODELS:
            raise ValueError(
                f"Unknown parallel iteration model {self.parallel_iteration_model!r}; "
                f"expected one of {sorted(_VALID_PARALLEL_MODELS)}"
            )

    def matches(self, target: tvm.Target) -> bool:
        if target.kind.name not in self.target_kinds:
            return False
        if self.supports_target is not None:
            return bool(self.supports_target(target))
        return True

    def get_pipeline(self, target: tvm.Target) -> PipelineSpec:
        _ = target
        return self.pipeline

    def get_device_codegen(self, target: tvm.Target) -> ComponentSpec:
        if self.device_codegen_resolver is not None:
            return self.device_codegen_resolver(target)
        return ComponentSpec(target.kind.name)

    def get_host_codegen(self, target_host: tvm.Target) -> ComponentSpec:
        return ComponentSpec(target_host.kind.name)

    def allowed_execution_backends(self, target: tvm.Target) -> tuple[str, ...]:
        _ = target
        return tuple(spec.name for spec in self.execution_backends)


@dataclass(frozen=True)
class BackendContext:
    module: BackendSpec
    target: tvm.Target
    target_host: tvm.Target
    execution_backend: ExecutionBackendSpec


_BACKENDS: dict[str, BackendSpec] = {}


def _noop_callback(*args: Any, **kwargs: Any) -> None:
    return None


def register_backend(backend: BackendSpec) -> BackendSpec:
    existing = _BACKENDS.get(backend.name)
    if existing is not None:
        if existing == backend:
            return existing
        raise ValueError(
            f"Backend {backend.name!r} is already registered with a different declaration"
        )

    overlapping = [
        other
        for other in _BACKENDS.values()
        if set(other.target_kinds) & set(backend.target_kinds)
    ]
    if overlapping and backend.supports_target is None:
        raise ValueError(
            f"Backend variant {backend.name!r} sharing target_kinds {backend.target_kinds} "
            f"must define supports_target"
        )

    _BACKENDS[backend.name] = backend
    for cb_name, cb_fn in backend.callbacks.items():
        tvm.register_global_func(cb_name, cb_fn)
    return backend


def list_backends() -> dict[str, BackendSpec]:
    return dict(_BACKENDS)


def get_backend(name: str) -> BackendSpec:
    if name not in _BACKENDS:
        raise KeyError(f"Unknown backend {name!r}")
    return _BACKENDS[name]


def create_backend_context(
    target: str | dict[str, Any] | tvm.Target,
    target_host: str | dict[str, Any] | tvm.Target = "c",
    execution_backend: str = "auto",
) -> BackendContext:
    tgt = tvm.Target(target)
    host = tvm.Target(target_host)

    # Prefer explicit predicate-qualified variants first, then default target_kind owners.
    selected: BackendSpec | None = None
    for cand in _BACKENDS.values():
        if cand.supports_target is not None and cand.matches(tgt):
            selected = cand
            break
    if selected is None:
        for cand in _BACKENDS.values():
            if cand.supports_target is None and cand.matches(tgt):
                selected = cand
                break
    if selected is None:
        raise ValueError(f"No registered backend matches target {tgt!r}")

    if execution_backend == "auto":
        exec_spec = selected.execution_backends[0]
    else:
        matched = [s for s in selected.execution_backends if s.name == execution_backend]
        if not matched:
            raise ValueError(
                f"Execution backend {execution_backend!r} is not supported by {selected.name!r}; "
                f"allowed: {selected.allowed_execution_backends(tgt)}"
            )
        exec_spec = matched[0]

    return BackendContext(
        module=selected,
        target=tgt,
        target_host=host,
        execution_backend=exec_spec,
    )


def _init_builtin_backends() -> None:
    cuda_pipeline = PipelineSpec("cuda")
    cuda_callbacks = {
        "tilelang_callback_cuda_validate": _noop_callback,
        "tilelang_callback_cuda_compile": _noop_callback,
    }
    hip_callbacks = {
        "tilelang_callback_hip_compile": _noop_callback,
    }

    register_backend(
        BackendSpec(
            name="cuda",
            target_kinds=("cuda",),
            execution_backends=(
                ExecutionBackendSpec("tvm_ffi", True),
                ExecutionBackendSpec("nvrtc", True),
                ExecutionBackendSpec("cython", True),
            ),
            callbacks=cuda_callbacks,
            pipeline=cuda_pipeline,
        )
    )
    register_backend(
        BackendSpec(
            name="cutedsl",
            target_kinds=("cuda",),
            execution_backends=(ExecutionBackendSpec("cutedsl", False),),
            supports_target=lambda t: "cutedsl" in t.keys,
            pipeline=cuda_pipeline,
            device_codegen_resolver=lambda _t: ComponentSpec("cutedsl"),
        )
    )
    register_backend(
        BackendSpec(
            name="rocm",
            target_kinds=("hip",),
            execution_backends=(
                ExecutionBackendSpec("tvm_ffi", True),
                ExecutionBackendSpec("cython", True),
            ),
            callbacks=hip_callbacks,
            pipeline=PipelineSpec("rocm"),
        )
    )
    register_backend(
        BackendSpec(
            name="cpu",
            target_kinds=("c", "llvm"),
            execution_backends=(
                ExecutionBackendSpec("cython", True),
                ExecutionBackendSpec("tvm_ffi", True),
            ),
            pipeline=PipelineSpec("cpu"),
        )
    )
    register_backend(
        BackendSpec(
            name="metal",
            target_kinds=("metal",),
            execution_backends=(
                ExecutionBackendSpec("torch", True),
                ExecutionBackendSpec("tvm_ffi", True),
            ),
            pipeline=PipelineSpec("metal"),
        )
    )
    register_backend(
        BackendSpec(
            name="webgpu",
            target_kinds=("webgpu",),
            execution_backends=(ExecutionBackendSpec("tvm_ffi", False),),
            pipeline=PipelineSpec("webgpu"),
        )
    )
    register_backend(
        BackendSpec(
            name="ascend",
            target_kinds=("ascend",),
            execution_backends=(
                ExecutionBackendSpec("tvm_ffi", True),
                ExecutionBackendSpec("cython", True),
            ),
            pipeline=PipelineSpec("ascend"),
        )
    )
    register_backend(
        BackendSpec(
            name="weft",
            target_kinds=("weft",),
            execution_backends=(ExecutionBackendSpec("weft_native", False),),
            parallel_iteration_model="independent_values",
            pipeline=PipelineSpec("weft"),
            device_codegen_resolver=lambda _t: ComponentSpec("weft"),
        )
    )


_init_builtin_backends()

__all__ = [
    "BackendContext",
    "BackendSpec",
    "ComponentSpec",
    "ExecutionBackendSpec",
    "PipelineSpec",
    "create_backend_context",
    "get_backend",
    "list_backends",
    "register_backend",
]
