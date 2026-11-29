"""PEP 517 / PEP 660 build backend for TileLang-Weft 2.0 sdist, editable, and portable native wheels."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

DIST_NAME = "tilelang"

ALLOWED_DIRS = (
    "cmake",
    "frontend",
    "levels",
    "exits",
    "runtime",
    "include",
    "agent",
    "tools",
    "doc",
    "examples",
    "test",
)
ROOT_FILES = (
    "CMakeLists.txt",
    "product.json",
    "pyproject.toml",
    "README.md",
    "AGENTS.md",
)


def _product_meta(root: Path) -> tuple[str, str, str]:
    decl = json.loads((root / "product.json").read_text(encoding="utf-8"))
    return decl["name"], decl["version"], decl["compilerinfra"]


def _pkg_info(version: str, ci_ver: str, readme: str) -> str:
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {DIST_NAME}",
        f"Version: {version}",
        "Summary: TileLang-Weft 2.0 native CPU tile compiler built on compilerinfra 0.6.0 and weft-core 0.2.0",
        "Requires-Python: >=3.10",
        f"Requires-Dist: compilerinfra=={ci_ver}",
        "Requires-Dist: weft-core==0.2.0",
        "License-Expression: MIT",
        "License-File: LICENSE",
        "Description-Content-Type: text/markdown",
        "",
        readme,
    ]
    return "\n".join(lines)


def get_requires_for_build_wheel(config_settings=None):
    return []


def get_requires_for_build_editable(config_settings=None):
    return []


def get_requires_for_build_sdist(config_settings=None):
    return []


def _write_dist_info(dist_info: Path, version: str, ci_ver: str, readme: str, tag: str) -> None:
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "licenses").mkdir(exist_ok=True)
    shutil.copyfile(Path.cwd() / "LICENSE", dist_info / "licenses" / "LICENSE")
    (dist_info / "METADATA").write_text(_pkg_info(version, ci_ver, readme), encoding="utf-8")
    (dist_info / "WHEEL").write_text(
        "\n".join(
            [
                "Wheel-Version: 1.0",
                "Generator: tilelang-weft-pep517",
                "Root-Is-Purelib: false",
                f"Tag: {tag}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    root = Path.cwd().resolve()
    _, version, ci_ver = _product_meta(root)
    readme = (root / "README.md").read_text(encoding="utf-8") if (root / "README.md").is_file() else ""
    plat = os.environ.get("TILELANG_WHEEL_PLATFORM", f"linux_{platform.machine()}")
    tag = f"py3-none-{plat}"
    dist_name = f"{DIST_NAME}-{version}.dist-info"
    dist_info = Path(metadata_directory) / dist_name
    _write_dist_info(dist_info, version, ci_ver, readme, tag)
    return dist_name


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    return prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def build_sdist(sdist_directory, config_settings=None):
    root = Path.cwd().resolve()
    _, version, ci_ver = _product_meta(root)
    readme = (root / "README.md").read_text(encoding="utf-8") if (root / "README.md").is_file() else ""
    archive_base = f"{DIST_NAME}-{version}"
    out_path = Path(sdist_directory) / f"{archive_base}.tar.gz"

    def _skip(p: Path) -> bool:
        return any(
            part == "__pycache__" or part.startswith(".") or part.endswith(".egg-info")
            for part in p.parts
        ) or p.suffix in {".pyc", ".pyo", ".so", ".o", ".a"}

    with tarfile.open(out_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        pkg_bytes = _pkg_info(version, ci_ver, readme).encode("utf-8")
        ti = tarfile.TarInfo(f"{archive_base}/PKG-INFO")
        ti.size = len(pkg_bytes)
        ti.mode = 0o644
        tf.addfile(ti, io.BytesIO(pkg_bytes))
        tf.add(root / "LICENSE", arcname=f"{archive_base}/LICENSE", recursive=False)

        for fname in ROOT_FILES:
            fpath = root / fname
            if fpath.is_file():
                tf.add(fpath, arcname=f"{archive_base}/{fname}", recursive=False)

        for dname in ALLOWED_DIRS:
            dpath = root / dname
            if not dpath.is_dir():
                continue
            for item in sorted(dpath.rglob("*")):
                rel = item.relative_to(root)
                if item.is_file() and not _skip(rel):
                    tf.add(item, arcname=f"{archive_base}/{rel.as_posix()}", recursive=False)

    return out_path.name


def _c_env() -> dict[str, str]:
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    return env


def _needed_libs(binary: Path) -> list[str]:
    readelf = shutil.which("readelf")
    if readelf:
        out = subprocess.check_output([readelf, "-d", str(binary)], text=True, errors="replace", env=_c_env())
        return re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", out)
    objdump = shutil.which("objdump")
    if objdump:
        out = subprocess.check_output([objdump, "-p", str(binary)], text=True, errors="replace", env=_c_env())
        return re.findall(r"NEEDED\s+(\S+)", out)
    return []


def _runpaths(binary: Path) -> list[str]:
    readelf = shutil.which("readelf")
    if not readelf:
        return []
    out = subprocess.check_output([readelf, "-d", str(binary)], text=True, errors="replace", env=_c_env())
    return re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^\]]+)\]", out)


def _audit_wheel_binaries(binaries: list[Path]) -> None:
    allow_shared_mlir = os.environ.get("TILELANG_ALLOW_SHARED_MLIR", "") == "1"
    for b in binaries:
        needed = _needed_libs(b)
        if not allow_shared_mlir:
            leaked = [
                lib
                for lib in needed
                if lib.startswith(("libMLIR", "libLLVM", "libxml2", "libedit", "libicu"))
            ]
            if leaked:
                raise RuntimeError(
                    f"{b.name} dynamically links {leaked}; build against a static MLIR/LLVM CompilerInfra SDK"
                )
        if b.suffix == ".so":
            rpaths = _runpaths(b)
            if rpaths:
                raise RuntimeError(f"{b.name} retains build-host RPATH/RUNPATH: {rpaths}")


def _pack_wheel_dir(wheel_root: Path, wheel_directory: Path, version: str, tag: str) -> str:
    records = []
    for f in sorted(wheel_root.rglob("*")):
        if not f.is_file():
            continue
        rel_posix = f.relative_to(wheel_root).as_posix()
        data = f.read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        records.append((rel_posix, f"sha256={digest}", str(len(data))))

    record_rel = f"{DIST_NAME}-{version}.dist-info/RECORD"
    rec_buf = io.StringIO()
    writer = csv.writer(rec_buf, lineterminator="\n")
    for row in records:
        writer.writerow(row)
    writer.writerow((record_rel, "", ""))
    (wheel_root / record_rel).write_text(rec_buf.getvalue(), encoding="utf-8")

    whl_name = f"{DIST_NAME}-{version}-{tag}.whl"
    whl_path = Path(wheel_directory) / whl_name
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(wheel_root.rglob("*")):
            if not f.is_file():
                continue
            rel_posix = f.relative_to(wheel_root).as_posix()
            zi = zipfile.ZipInfo(rel_posix)
            zi.compress_type = zipfile.ZIP_DEFLATED
            mode = stat.S_IMODE(f.stat().st_mode)
            if f.parent.name == "bin" or mode & 0o111:
                zi.external_attr = (stat.S_IFREG | 0o755) << 16
            else:
                zi.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(zi, f.read_bytes())
    return whl_name


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    root = Path.cwd().resolve()
    _, version, ci_ver = _product_meta(root)
    readme = (root / "README.md").read_text(encoding="utf-8") if (root / "README.md").is_file() else ""
    plat = os.environ.get("TILELANG_WHEEL_PLATFORM", f"linux_{platform.machine()}")
    tag = f"py3-none-{plat}"

    with tempfile.TemporaryDirectory(prefix="tilelang-editable-wheel-") as tmp:
        wheel_root = Path(tmp) / "wheel"
        wheel_root.mkdir()
        pth_path = wheel_root / f"_{DIST_NAME}_editable.pth"
        pth_path.write_text(f"{root / 'frontend' / 'python'}\n", encoding="utf-8")
        dist_info = wheel_root / f"{DIST_NAME}-{version}.dist-info"
        _write_dist_info(dist_info, version, ci_ver, readme, tag)
        return _pack_wheel_dir(wheel_root, Path(wheel_directory), version, tag)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    root = Path.cwd().resolve()
    product_name, version, ci_ver = _product_meta(root)
    readme = (root / "README.md").read_text(encoding="utf-8") if (root / "README.md").is_file() else ""
    plat = os.environ.get("TILELANG_WHEEL_PLATFORM", f"linux_{platform.machine()}")
    tag = f"py3-none-{plat}"

    py_bin_dir = Path(sys.executable).resolve().parent
    cmake = (
        os.environ.get("CMAKE_EXECUTABLE")
        or (str(py_bin_dir / "cmake") if (py_bin_dir / "cmake").is_file() else None)
        or shutil.which("cmake")
    )
    if not cmake:
        raise FileNotFoundError("cmake >= 3.22 is required to build tilelang_weft from source")

    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "16")

    with tempfile.TemporaryDirectory(prefix="tilelang-wheel-build-") as tmp:
        tmp_path = Path(tmp)
        build_dir = tmp_path / "build"
        stage_dir = tmp_path / "stage"
        wheel_root = tmp_path / "wheel"
        wheel_root.mkdir()

        cfg_cmd = [
            cmake,
            "-S",
            str(root),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DTILELANG_PORTABLE_BINARY=ON",
            "-DCMAKE_INSTALL_LIBDIR=lib",
            f"-DCMAKE_INSTALL_PREFIX={stage_dir}",
            f"-DPython3_EXECUTABLE={sys.executable}",
        ]
        ninja = (str(py_bin_dir / "ninja") if (py_bin_dir / "ninja").is_file() else None) or shutil.which("ninja")
        if ninja:
            cfg_cmd.extend(["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"])

        for var in ("CMAKE_PREFIX_PATH", "CompilerInfra_DIR", "MLIR_DIR", "LLVM_DIR"):
            val = os.environ.get(var, "").strip()
            if val:
                if var == "CMAKE_PREFIX_PATH":
                    val = ";".join(p for p in re.split(r"[;:]", val) if p)
                cfg_cmd.append(f"-D{var}={val}")
        if not os.environ.get("CompilerInfra_DIR", "").strip():
            raw_prefixes = os.environ.get("CMAKE_PREFIX_PATH", "")
            for pref in (p.strip() for p in re.split(r"[;:]", raw_prefixes) if p.strip()):
                for sub in ("lib/cmake/CompilerInfra", "lib64/cmake/CompilerInfra"):
                    cand = Path(pref) / sub
                    if (cand / "CompilerInfraConfig.cmake").is_file():
                        cfg_cmd.append(f"-DCompilerInfra_DIR={cand}")
                        break
                else:
                    continue
                break
        extra = os.environ.get("TILELANG_CMAKE_ARGS", "").strip()
        if extra:
            cfg_cmd.extend(extra.split())

        subprocess.run(cfg_cmd, check=True)
        subprocess.run([cmake, "--build", str(build_dir), "-j", str(jobs)], check=True)
        subprocess.run([cmake, "--install", str(build_dir)], check=True)

        libdir = next(
            (stage_dir / d for d in ("lib", "lib64") if (stage_dir / d / f"lib{product_name}.so").exists()),
            None,
        )
        if libdir is None:
            raise FileNotFoundError(f"lib{product_name}.so missing from CMake install stage {stage_dir}")

        real_so = (libdir / f"lib{product_name}.so").resolve(strict=True)
        compile_bin = (stage_dir / "bin" / f"{product_name}-compile").resolve(strict=True)

        strip_tool = shutil.which("strip")
        if strip_tool:
            subprocess.run([strip_tool, "--strip-debug", str(real_so)], check=False)
            subprocess.run([strip_tool, "--strip-debug", str(compile_bin)], check=False)

        patchelf = shutil.which("patchelf")
        if patchelf:
            subprocess.run([patchelf, "--remove-rpath", str(real_so)], check=False)

        _audit_wheel_binaries([real_so, compile_bin])

        pkg_src = root / "frontend" / "python" / DIST_NAME
        pkg_dst = wheel_root / DIST_NAME
        pkg_dst.mkdir(parents=True)
        for py in sorted(pkg_src.rglob("*.py")):
            rel = py.relative_to(pkg_src)
            out_py = pkg_dst / rel
            out_py.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(py, out_py)

        bundled = pkg_dst / "_bundled"
        (bundled / "lib").mkdir(parents=True)
        (bundled / "bin").mkdir(parents=True)
        shutil.copy2(real_so, bundled / "lib" / f"lib{product_name}.so")
        (bundled / "lib" / f"lib{product_name}.so.python").write_text("python3\n", encoding="utf-8")
        shutil.copytree(libdir / f"{product_name}.assets", bundled / "lib" / f"{product_name}.assets")
        shutil.copy2(compile_bin, bundled / "bin" / f"{product_name}-compile")
        os.chmod(bundled / "bin" / f"{product_name}-compile", 0o755)
        if (stage_dir / "include" / product_name).is_dir():
            shutil.copytree(stage_dir / "include" / product_name, bundled / "include" / product_name)

        if patchelf:
            subprocess.run(
                [patchelf, "--set-rpath", "$ORIGIN/../lib", str(bundled / "bin" / f"{product_name}-compile")],
                check=False,
            )

        dist_info = wheel_root / f"{DIST_NAME}-{version}.dist-info"
        _write_dist_info(dist_info, version, ci_ver, readme, tag)
        return _pack_wheel_dir(wheel_root, Path(wheel_directory), version, tag)
