"""Rust 原生动态库（vrc_nav / vrc_ardy）的编译、打包拷贝与单提交 orphan 产物分支管理。

设计目标：
* ``master`` 分支始终 0 字节二进制产物（``backend/_native/`` 与 ``native/*/target/`` 均在 ``.gitignore``）；
* ``publish`` 用 Git 底层 plumbing（``hash-object`` / ``mktree`` / ``commit-tree`` / ``update-ref``）
  在独立 orphan 分支（默认 ``native-bin``）上生成**无父提交的单根提交**，不切换工作区、不留旧版本历史；
* ``pull`` 对无 Rust 工具链的克隆机做 ``--depth=1`` 浅拉取并按 SHA-256 校验落盘到 ``backend/_native/``；
* ``packaging/build_neko.py`` 调用 ``ensure_packaged_native`` 将最新动态库直接打入 ``.neko-plugin``。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

DEFAULT_BRANCH = "native-bin"
DEFAULT_REMOTE = "origin"
MANIFEST_NAME = "manifest.json"
NATIVE_STAGE_REL = Path("backend") / "_native"


@dataclass(frozen=True)
class CrateSpec:
    name: str
    crate_rel: Path
    stem: str
    required: bool = False

    def lib_filename(self, sys_platform: str | None = None) -> str:
        plat = sys.platform if sys_platform is None else sys_platform
        if plat == "win32":
            return f"{self.stem}.dll"
        if plat == "darwin":
            return f"lib{self.stem}.dylib"
        return f"lib{self.stem}.so"

    def release_path(self, root: Path, sys_platform: str | None = None) -> Path:
        return root / self.crate_rel / "target" / "release" / self.lib_filename(sys_platform)


CRATES: dict[str, CrateSpec] = {
    "nav": CrateSpec("nav", Path("native") / "nav", "vrc_nav", required=True),
    "ardy": CrateSpec("ardy", Path("native") / "ardy", "vrc_ardy", required=False),
}


def platform_tag() -> str:
    sys_name = {"win32": "windows", "darwin": "darwin"}.get(sys.platform, sys.platform)
    arch = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(arch, arch)
    return f"{sys_name}-{arch}"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def crate_source_sha256(crate_dir: Path) -> str:
    """对 Cargo.toml、Cargo.lock 与 src/**/*.rs 做确定性哈希，用于判定是否需重编。"""
    h = hashlib.sha256()
    files: list[Path] = []
    for fixed in ("Cargo.toml", "Cargo.lock"):
        p = crate_dir / fixed
        if p.is_file():
            files.append(p)
    src_dir = crate_dir / "src"
    if src_dir.is_dir():
        files.extend(sorted(p for p in src_dir.rglob("*.rs") if p.is_file()))
    for p in files:
        rel = p.relative_to(crate_dir).as_posix().encode("utf-8")
        h.update(rel + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _prune_old_backups(directory: Path, base_name: str) -> None:
    if not directory.is_dir():
        return
    prefix = f"{base_name}.old"
    for p in directory.iterdir():
        if p.name.startswith(prefix) and p.is_file():
            try:
                p.unlink()
            except OSError:
                pass


def safe_replace_file(src: Path, dst: Path) -> None:
    """安全覆盖目标文件：Windows 上若旧 DLL 正在被运行进程映射，先改名挪开再写入。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    _prune_old_backups(dst.parent, dst.name)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}.{time.time_ns()}")
    shutil.copy2(src, tmp)
    try:
        os.replace(tmp, dst)
        return
    except PermissionError:
        if dst.exists():
            backup = dst.with_name(f"{dst.name}.old.{os.getpid()}.{time.time_ns()}")
            os.replace(dst, backup)
            os.replace(tmp, dst)
            return
        tmp.unlink(missing_ok=True)
        raise
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _move_locked_before_cargo(release_lib: Path) -> None:
    if not release_lib.is_file():
        return
    _prune_old_backups(release_lib.parent, release_lib.name)
    try:
        with release_lib.open("r+b"):
            return
    except PermissionError:
        backup = release_lib.with_name(f"{release_lib.name}.old.{os.getpid()}.{time.time_ns()}")
        os.replace(release_lib, backup)


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def build_native(
    root: Path,
    *,
    crates: Sequence[str] = ("nav", "ardy"),
    force: bool = False,
) -> dict[str, Any]:
    """按需编译本地 Rust 原生库并刷新 ``backend/_native/`` 与 ``manifest.json``。"""
    root = root.resolve()
    out_dir = root / NATIVE_STAGE_REL
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_NAME
    prev = _read_manifest(manifest_path)
    prev_artifacts = prev.get("artifacts") if isinstance(prev.get("artifacts"), dict) else {}

    plat = platform_tag()
    artifacts: dict[str, dict[str, Any]] = {}
    rebuilt: list[str] = []
    for key in crates:
        spec = CRATES[key]
        crate_dir = root / spec.crate_rel
        manifest_toml = crate_dir / "Cargo.toml"
        if not manifest_toml.is_file():
            if spec.required:
                raise FileNotFoundError(f"缺少必需 Rust 工程: {manifest_toml}")
            continue
        src_sha = crate_source_sha256(crate_dir)
        lib_name = spec.lib_filename()
        dst_lib = out_dir / lib_name
        prev_entry = prev_artifacts.get(key) if isinstance(prev_artifacts.get(key), dict) else None
        up_to_date = (
            not force
            and prev_entry is not None
            and prev_entry.get("platform") == plat
            and prev_entry.get("source_sha256") == src_sha
            and dst_lib.is_file()
            and file_sha256(dst_lib) == prev_entry.get("sha256")
        )
        if up_to_date:
            artifacts[key] = dict(prev_entry)
            continue
        release_lib = spec.release_path(root)
        _move_locked_before_cargo(release_lib)
        cmd = ["cargo", "build", "--locked", "--release", "--manifest-path", str(manifest_toml)]
        subprocess.run(cmd, cwd=root, check=True)
        if not release_lib.is_file():
            raise FileNotFoundError(f"编译完成但未找到产物: {release_lib}")
        safe_replace_file(release_lib, dst_lib)
        rebuilt.append(key)
        artifacts[key] = {
            "crate": key,
            "file": lib_name,
            "platform": plat,
            "bytes": dst_lib.stat().st_size,
            "sha256": file_sha256(dst_lib),
            "source_sha256": src_sha,
            "required": spec.required,
        }

    manifest = {
        "schema": 1,
        "platform": plat,
        "artifacts": artifacts,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest, "rebuilt": rebuilt, "out_dir": str(out_dir)}


def _git(root: Path, args: Sequence[str], *, input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=root,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} 失败（exit={proc.returncode}）: {err}")
    return proc.stdout


def publish_orphan(
    root: Path,
    *,
    branch: str = DEFAULT_BRANCH,
    remote: str = DEFAULT_REMOTE,
    crates: Sequence[str] = ("nav", "ardy"),
    build: bool = True,
    force_build: bool = False,
    push: bool = False,
) -> dict[str, Any]:
    """将 ``backend/_native/`` 写入无父提交的单根 orphan 分支（零历史膨胀，不碰工作区）。"""
    root = root.resolve()
    if build:
        build_native(root, crates=crates, force=force_build)
    out_dir = root / NATIVE_STAGE_REL
    manifest_path = out_dir / MANIFEST_NAME
    manifest = _read_manifest(manifest_path)
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), dict) else {}
    if "nav" not in artifacts:
        raise RuntimeError(f"{manifest_path} 中缺少必需产物 nav，请先执行 build")
    plat = str(manifest.get("platform") or platform_tag())

    # 先构建 <platform>/ 子树（manifest.json + 各动态库），再挂到单提交根树。
    sub_entries: list[str] = []
    files_to_pack: list[tuple[str, Path]] = [(MANIFEST_NAME, manifest_path)]
    for key in sorted(artifacts):
        entry = artifacts[key]
        fname = str(entry["file"])
        fpath = out_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"缺少待发布产物: {fpath}")
        if file_sha256(fpath) != entry.get("sha256"):
            raise ValueError(f"产物哈希与 manifest 不一致: {fpath}")
        files_to_pack.append((fname, fpath))

    for fname, fpath in sorted(files_to_pack, key=lambda x: x[0]):
        blob = _git(root, ["hash-object", "-w", str(fpath)]).decode("ascii").strip()
        sub_entries.append(f"100644 blob {blob}\t{fname}")
    sub_tree = _git(root, ["mktree"], input_bytes=("\n".join(sub_entries) + "\n").encode("utf-8")).decode("ascii").strip()

    index_payload = json.dumps(
        {"schema": 1, "platforms": {plat: {k: v["sha256"] for k, v in sorted(artifacts.items())}}},
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8") + b"\n"
    idx_blob = _git(root, ["hash-object", "-w", "--stdin"], input_bytes=index_payload).decode("ascii").strip()

    root_entries = sorted([
        f"100644 blob {idx_blob}\t{MANIFEST_NAME}",
        f"040000 tree {sub_tree}\t{plat}",
    ], key=lambda line: line.split("\t", 1)[1])
    root_tree = _git(root, ["mktree"], input_bytes=("\n".join(root_entries) + "\n").encode("utf-8")).decode("ascii").strip()

    head_short = "unknown"
    try:
        head_short = _git(root, ["rev-parse", "--short", "HEAD"]).decode("ascii").strip()
    except RuntimeError:
        pass
    msg = f"native-bin({plat}): refresh from {head_short}\n"
    # 刻意不传 -p：每次刷新都是独立单提交根，历史深度恒为 1，不累积旧 DLL 历史。
    commit = _git(root, ["commit-tree", root_tree], input_bytes=msg.encode("utf-8")).decode("ascii").strip()
    ref = f"refs/heads/{branch}"
    _git(root, ["update-ref", ref, commit])
    pushed = False
    if push:
        _git(root, ["push", "--force", remote, f"{ref}:{ref}"])
        _git(root, ["update-ref", f"refs/remotes/{remote}/{branch}", commit])
        pushed = True
    return {
        "branch": branch,
        "commit": commit,
        "platform": plat,
        "files": [f"{plat}/{fn}" for fn, _ in files_to_pack],
        "pushed": pushed,
    }


def pull_orphan(
    root: Path,
    *,
    branch: str = DEFAULT_BRANCH,
    remote: str = DEFAULT_REMOTE,
    fetch: bool = True,
) -> dict[str, Any]:
    """从 orphan 产物分支浅拉取并校验最新动态库到 ``backend/_native/``（不碰工作区与 master）。"""
    root = root.resolve()
    ref = f"refs/remotes/{remote}/{branch}" if fetch else f"refs/heads/{branch}"
    if fetch:
        _git(root, ["fetch", "--depth=1", "--force", remote, f"refs/heads/{branch}:{ref}"])
    else:
        # 本地若无 refs/heads/<branch>，退回查已有远端跟踪引用。
        try:
            _git(root, ["rev-parse", "--verify", ref])
        except RuntimeError:
            ref = f"refs/remotes/{remote}/{branch}"
    plat = platform_tag()
    raw_manifest = _git(root, ["show", f"{ref}:{plat}/{MANIFEST_NAME}"])
    manifest = json.loads(raw_manifest.decode("utf-8"))
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), dict) else {}
    if "nav" not in artifacts:
        raise RuntimeError(f"{ref}:{plat}/{MANIFEST_NAME} 中缺少必需产物 nav")

    out_dir = root / NATIVE_STAGE_REL
    out_dir.mkdir(parents=True, exist_ok=True)
    stale_warnings: list[str] = []
    pulled_files: list[str] = []
    for key, entry in sorted(artifacts.items()):
        fname = str(entry["file"])
        data = _git(root, ["show", f"{ref}:{plat}/{fname}"])
        got_sha = hashlib.sha256(data).hexdigest()
        exp_sha = str(entry.get("sha256") or "")
        if got_sha != exp_sha:
            raise ValueError(f"拉取产物校验失败 {fname}: got={got_sha}, expected={exp_sha}")
        tmp = out_dir / f"{fname}.pull.{os.getpid()}.{time.time_ns()}"
        tmp.write_bytes(data)
        try:
            safe_replace_file(tmp, out_dir / fname)
        finally:
            tmp.unlink(missing_ok=True)
        pulled_files.append(fname)
        spec = CRATES.get(key)
        if spec is not None and (root / spec.crate_rel / "Cargo.toml").is_file():
            local_src = crate_source_sha256(root / spec.crate_rel)
            if entry.get("source_sha256") and local_src != entry["source_sha256"]:
                stale_warnings.append(f"{key}: 拉取产物源码哈希与本地 native/{key} 不一致，如需同步请运行 build")

    (out_dir / MANIFEST_NAME).write_bytes(raw_manifest)
    return {
        "ref": ref,
        "platform": plat,
        "files": pulled_files,
        "out_dir": str(out_dir),
        "warnings": stale_warnings,
    }


def ensure_packaged_native(root: Path, stage_native_dir: Path) -> dict[str, Any]:
    """供 ``packaging/build_neko.py`` 调用：确保最新动态库就位并拷贝到暂存包 ``backend/_native/``。"""
    root = root.resolve()
    out_dir = root / NATIVE_STAGE_REL
    if shutil.which("cargo") is not None and (root / CRATES["nav"].crate_rel / "Cargo.toml").is_file():
        build_native(root, crates=("nav", "ardy"), force=False)
    manifest_path = out_dir / MANIFEST_NAME
    manifest = _read_manifest(manifest_path)
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), dict) else {}
    nav_name = CRATES["nav"].lib_filename()
    nav_src = out_dir / nav_name
    if not nav_src.is_file():
        rel_fallback = CRATES["nav"].release_path(root)
        if rel_fallback.is_file():
            safe_replace_file(rel_fallback, nav_src)
        else:
            raise FileNotFoundError(
                f"打包缺少必需动态库 {nav_src}；请先运行 `python packaging/native_artifacts.py build` "
                "或 `python packaging/native_artifacts.py pull`"
            )
    stage_native_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for key, spec in CRATES.items():
        fname = spec.lib_filename()
        src = out_dir / fname
        if not src.is_file():
            rel_fb = spec.release_path(root)
            if rel_fb.is_file():
                src = rel_fb
        if src.is_file():
            shutil.copy2(src, stage_native_dir / fname)
            copied.append(fname)
        elif spec.required:
            raise FileNotFoundError(f"打包缺少必需动态库: {fname}")
    if manifest_path.is_file():
        shutil.copy2(manifest_path, stage_native_dir / MANIFEST_NAME)
        copied.append(MANIFEST_NAME)
    elif artifacts:
        (stage_native_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        copied.append(MANIFEST_NAME)
    return {"copied": copied, "platform": platform_tag()}


def status_native(root: Path) -> dict[str, Any]:
    root = root.resolve()
    out_dir = root / NATIVE_STAGE_REL
    manifest = _read_manifest(out_dir / MANIFEST_NAME)
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), dict) else {}
    report: dict[str, Any] = {"platform": platform_tag(), "out_dir": str(out_dir), "crates": {}}
    for key, spec in CRATES.items():
        fname = spec.lib_filename()
        dst = out_dir / fname
        rel = spec.release_path(root)
        crate_dir = root / spec.crate_rel
        src_sha = crate_source_sha256(crate_dir) if (crate_dir / "Cargo.toml").is_file() else None
        entry = artifacts.get(key) if isinstance(artifacts.get(key), dict) else None
        dst_sha = file_sha256(dst) if dst.is_file() else None
        report["crates"][key] = {
            "required": spec.required,
            "staged_exists": dst.is_file(),
            "release_exists": rel.is_file(),
            "source_matches_manifest": bool(entry and src_sha and entry.get("source_sha256") == src_sha),
            "staged_matches_manifest": bool(entry and dst_sha and entry.get("sha256") == dst_sha),
            "file": fname,
        }
    return report


PRE_PUSH_HOOK_MARKER = "# native-artifacts-pre-push"


def _git_rev_parse(root: Path, ref: str) -> str | None:
    try:
        return _git(root, ["rev-parse", "--verify", "--quiet", ref]).decode("ascii").strip() or None
    except RuntimeError:
        return None


def check_push(
    root: Path,
    *,
    branch: str = DEFAULT_BRANCH,
    remote: str = DEFAULT_REMOTE,
    pushed_refs: Sequence[str] = (),
) -> dict[str, Any]:
    """本地零联网检查远端 ``<remote>/<branch>`` 是否落后于当前 ``native/`` 源码或本地分支（只告警不拦截）。"""
    root = root.resolve()
    target_ref = f"refs/heads/{branch}"
    if any(r == target_ref for r in pushed_refs):
        return {"ok": True, "skipped": True, "warnings": []}

    plat = platform_tag()
    remote_ref = f"refs/remotes/{remote}/{branch}"
    remote_oid = _git_rev_parse(root, remote_ref)
    local_oid = _git_rev_parse(root, target_ref)
    warnings: list[str] = []

    if remote_oid is None:
        if local_oid is not None:
            warnings.append(f"远端 {remote}/{branch} 尚未推送（本地 {branch} 为 {local_oid[:7]}）")
        else:
            warnings.append(f"远端 {remote}/{branch} 尚未同步（本地无跟踪引用）")
    else:
        stale_crates: list[str] = []
        manifest: dict[str, Any] | None = None
        try:
            raw = _git(root, ["show", f"{remote_oid}:{plat}/{MANIFEST_NAME}"])
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                manifest = parsed
        except (RuntimeError, UnicodeDecodeError, json.JSONDecodeError):
            manifest = None
        if manifest is None:
            warnings.append(f"远端 {remote}/{branch} 缺少当前平台 {plat} 的 {MANIFEST_NAME}")
        else:
            artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), dict) else {}
            for key, spec in CRATES.items():
                crate_dir = root / spec.crate_rel
                if not (crate_dir / "Cargo.toml").is_file():
                    continue
                local_src = crate_source_sha256(crate_dir)
                entry = artifacts.get(key) if isinstance(artifacts.get(key), dict) else None
                if entry is None:
                    if spec.required:
                        stale_crates.append(f"{key}(缺失)")
                elif entry.get("source_sha256") != local_src:
                    stale_crates.append(key)
            if stale_crates:
                warnings.append(
                    f"远端 {remote}/{branch} 产物落后于当前 native/ 源码（{', '.join(stale_crates)} 已变更）"
                )
        if local_oid is not None and local_oid != remote_oid:
            warnings.append(
                f"本地 {branch}（{local_oid[:7]}）已刷新但尚未推送到 {remote}/{branch}（{remote_oid[:7]}）"
            )

    return {
        "ok": not warnings,
        "skipped": False,
        "platform": plat,
        "remote": remote,
        "branch": branch,
        "warnings": warnings,
    }


def _hook_script(branch: str) -> str:
    return "\n".join([
        "#!/bin/sh",
        f"{PRE_PUSH_HOOK_MARKER} (managed by packaging/native_artifacts.py install-hook)",
        "# 仅在远端 native-bin 落后于当前 native/ 源码或本地分支时打印提醒，恒返回 0，不拦截 git push。",
        'REMOTE="${1:-origin}"',
        'ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"',
        'PY="$ROOT/.venv/Scripts/python.exe"',
        'if [ ! -x "$PY" ]; then',
        '  PY="$ROOT/.venv/bin/python"',
        "fi",
        'if [ ! -x "$PY" ]; then',
        '  PY="$(command -v python3 || command -v python || true)"',
        "fi",
        'if [ -n "$PY" ] && [ -f "$ROOT/packaging/native_artifacts.py" ]; then',
        f'  "$PY" "$ROOT/packaging/native_artifacts.py" check-push --branch "{branch}" --remote "$REMOTE" --stdin-refs || true',
        "fi",
        "exit 0",
        "",
    ])


def install_hook(root: Path, *, branch: str = DEFAULT_BRANCH, force: bool = False) -> dict[str, Any]:
    """安装只告警不拦截的本地 ``pre-push`` Git 钩子（自动兼容 worktree 与 core.hooksPath）。"""
    root = root.resolve()
    hooks_raw = _git(root, ["rev-parse", "--git-path", "hooks"]).decode("utf-8").strip()
    hooks_dir = Path(hooks_raw)
    if not hooks_dir.is_absolute():
        hooks_dir = (root / hooks_dir).resolve()
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / "pre-push"
    if hook_path.exists():
        existing = hook_path.read_text(encoding="utf-8", errors="replace")
        if PRE_PUSH_HOOK_MARKER not in existing and not force:
            raise FileExistsError(
                f"已存在自定义钩子 {hook_path}（不含 {PRE_PUSH_HOOK_MARKER} 标记）；"
                "如需覆盖请显式传入 --force"
            )
    hook_path.write_text(_hook_script(branch), encoding="utf-8", newline="\n")
    try:
        os.chmod(hook_path, 0o755)
    except OSError:
        pass
    return {"hook_path": str(hook_path), "branch": branch, "installed": True}


def _parse_stdin_pushed_refs() -> list[str]:
    refs: list[str] = []
    if sys.stdin is None or sys.stdin.isatty():
        return refs
    for line in sys.stdin:
        parts = line.strip().split()
        if len(parts) >= 3:
            refs.append(parts[0])
            refs.append(parts[2])
    return refs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="管理 Rust 原生动态库编译与单提交 orphan 产物分支")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="按需编译 native/nav 与 native/ardy 并刷新 backend/_native/")
    p_build.add_argument("--force", action="store_true", help="忽略源码哈希强制重编")

    p_pub = sub.add_parser("publish", help="写入单提交 orphan 分支（默认不 push，加 --push 强推覆盖远端）")
    p_pub.add_argument("--branch", default=DEFAULT_BRANCH)
    p_pub.add_argument("--remote", default=DEFAULT_REMOTE)
    p_pub.add_argument("--no-build", action="store_true", help="跳过编译，直接发布现有 backend/_native/")
    p_pub.add_argument("--force-build", action="store_true")
    p_pub.add_argument("--push", action="store_true", help="强推单提交 orphan 分支到远端（不占历史空间）")

    p_pull = sub.add_parser("pull", help="从 orphan 产物分支浅拉取最新动态库到 backend/_native/")
    p_pull.add_argument("--branch", default=DEFAULT_BRANCH)
    p_pull.add_argument("--remote", default=DEFAULT_REMOTE)
    p_pull.add_argument("--no-fetch", action="store_true", help="仅从本地已有分支/跟踪引用提取，不联网 fetch")

    sub.add_parser("status", help="检查本地动态库与 Rust 源码是否同步")

    p_chk = sub.add_parser("check-push", help="检查远端 native-bin 是否落后并仅打印提醒（恒返回 0）")
    p_chk.add_argument("--branch", default=DEFAULT_BRANCH)
    p_chk.add_argument("--remote", default=DEFAULT_REMOTE)
    p_chk.add_argument("--stdin-refs", action="store_true", help="从 git pre-push 标准输入读取本次推送引用")

    p_hook = sub.add_parser("install-hook", help="安装只打印警告不拦截的本地 .git/hooks/pre-push 钩子")
    p_hook.add_argument("--branch", default=DEFAULT_BRANCH)
    p_hook.add_argument("--force", action="store_true", help="覆盖已有的非托管 pre-push 钩子")

    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if args.cmd == "build":
        res = build_native(root, force=args.force)
    elif args.cmd == "publish":
        res = publish_orphan(
            root, branch=args.branch, remote=args.remote,
            build=not args.no_build, force_build=args.force_build, push=args.push,
        )
    elif args.cmd == "pull":
        res = pull_orphan(root, branch=args.branch, remote=args.remote, fetch=not args.no_fetch)
    elif args.cmd == "check-push":
        pushed_refs = _parse_stdin_pushed_refs() if args.stdin_refs else []
        res = check_push(root, branch=args.branch, remote=args.remote, pushed_refs=pushed_refs)
        if res["warnings"]:
            sys.stderr.write(
                f"[native-bin 提醒] {'；'.join(res['warnings'])}。\n"
                "  如需同步最新预编译产物，请执行：\n"
                f"    .\\.venv\\Scripts\\python.exe packaging/native_artifacts.py publish --push"
                f"{'' if args.branch == DEFAULT_BRANCH else f' --branch {args.branch}'}"
                f"{'' if args.remote == DEFAULT_REMOTE else f' --remote {args.remote}'}\n"
            )
        return 0
    elif args.cmd == "install-hook":
        res = install_hook(root, branch=args.branch, force=args.force)
    else:
        res = status_native(root)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
