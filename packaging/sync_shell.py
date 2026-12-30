"""导出/同步完全解耦的纯轻量 N.E.K.O 插件外壳（零 backend、零 models、零 vendor）。

用法示例：
  # 1) 导出到独立目录（可直接交给 N.E.K.O 作为开发/安装插件目录）
  python packaging/sync_shell.py --dest build/neko_anyadance_body_shell

  # 2) 使用 N.E.K.O 官方打包器打成超轻量 .neko-plugin 安装包
  python packaging/sync_shell.py --build --host H:\\AI\\neko-music\\N.E.K.O

  # 3) 覆盖独立后端地址/令牌
  python packaging/sync_shell.py --dest build/neko_anyadance_body_shell --url http://127.0.0.1:48912 --token dev
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tomllib

# 插件外壳运行所需的全部纯 Python 文件与清单（100% 仅依赖 Python 标准库 + N.E.K.O SDK）。
SHELL_FILES: tuple[str, ...] = (
    "__init__.py",
    "body_client.py",
    "chatbox_relay.py",
    "plugin_config.py",
    "frame_budget.py",
    "instructions.py",
    "motion_tag_relay.py",
    "tool_defs.py",
    "world_salience.py",
    "plugin.toml",
    "LICENSE",
)

SHELL_OPTIONAL_DIRS: tuple[str, ...] = ("ui",)

# 绝不允许混入轻量插件外壳的后端/重依赖路径前缀或模块名。
_FORBIDDEN_IMPORTS: frozenset[str] = frozenset({
    "torch",
    "timm",
    "cv2",
    "numpy",
    "onnxruntime",
    "openvino",
    "PIL",
    "dxcam",
    "scipy",
    "winrt",
})

# 只保留接入端读取的参数。旧全量包仍使用原始清单。
_SHELL_OPTIONS = {
    "backend": ("mode", "url", "token", "health_timeout_s"),
    "chatbox_relay": ("enabled", "poll_interval_s", "max_count", "max_chars", "include_speaker"),
    "vision": ("frame_max_per_minute",),
    "motion": ("default_duration_ms",),
    "safety": ("max_action_duration_ms",),
    "input": ("primary",),
    "vrchat_osc": ("enabled", "input_pulse_ms"),
}


def _shell_manifest(toml_text: str, *, url: str | None, token: str | None) -> str:
    """原样保留宿主元数据和多行工具定义，按白名单重建其余标量配置。"""
    source = tomllib.loads(toml_text)
    # 清单的 plugin 和 plugin_runtime 表可能包含数组表及内联对象。
    blocks = re.split(r"(?m)(?=^\[+[a-zA-Z_])", toml_text)
    metadata = [block.rstrip() for block in blocks if re.match(r"^\[+(?:plugin|plugin_runtime)[.\]]", block)]
    result = ["\n\n".join(metadata)]
    for section, keys in _SHELL_OPTIONS.items():
        opts = dict(source.get(section, {}))
        if section == "backend":
            opts["mode"] = "external"
            opts["url"] = url if url is not None else opts.get("url", "http://127.0.0.1:48912")
            opts["token"] = token if token is not None else opts.get("token", "dev")
        # 这些选项均为字符串、布尔值和数字，使用带转义的 TOML 基本字符串。
        lines = [f"{key} = {json.dumps(opts[key], ensure_ascii=False, allow_nan=False)}"
                 for key in keys if key in opts]
        if lines:
            result.append("\n".join([f"[{section}]", *lines]))
    text = "\n\n".join(result) + "\n"
    manifest = tomllib.loads(text)
    for key in ("plugin", "plugin_runtime"):
        if manifest.get(key) != source.get(key):
            raise ValueError(f"导出插件清单时丢失元数据 {key}")
    return text


def verify_shell_isolation(shell_dir: Path) -> dict[str, object]:
    """静态校验导出的插件外壳不含任何后端运行体或第三方重依赖导入。"""
    py_files = sorted(shell_dir.rglob("*.py"))
    if not py_files:
        raise RuntimeError(f"shell directory contains no python files: {shell_dir}")

    # 同步到旧目录时也要识别上个版本残留的身体模块。
    for forbidden in ("backend", "body.toml", "models", "vendor"):
        if (shell_dir / forbidden).exists():
            raise RuntimeError(f"shell directory must not contain {forbidden}")

    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(shell_dir).as_posix()
        if rel not in SHELL_FILES:
            violations.append(f"未声明的 Python 文件 {rel}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in _FORBIDDEN_IMPORTS or (stdlib and top not in stdlib and top != "plugin"):
                        violations.append(f"{rel}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = ("." * node.level) + (node.module or "")
                if node.level > 0:
                    if node.level != 1 or not node.module or f"{node.module}.py" not in SHELL_FILES:
                        violations.append(f"{rel}: from {mod}")
                else:
                    top = (node.module or "").split(".", 1)[0]
                    if top in _FORBIDDEN_IMPORTS or (stdlib and top not in stdlib and top != "plugin"):
                        violations.append(f"{rel}: from {node.module}")
    if violations:
        raise RuntimeError("shell isolation violated:\n  " + "\n  ".join(violations))

    manifest = tomllib.loads((shell_dir / "plugin.toml").read_text(encoding="utf-8"))
    backend_cfg = manifest.get("backend") or {}
    if backend_cfg.get("mode") != "external":
        raise RuntimeError(f"shell plugin.toml must set backend.mode='external', got {backend_cfg!r}")

    total_bytes = sum(p.stat().st_size for p in shell_dir.rglob("*") if p.is_file())
    return {
        "shell_dir": str(shell_dir),
        "py_files": len(py_files),
        "total_bytes": total_bytes,
        "backend_url": backend_cfg.get("url"),
        "backend_mode": backend_cfg.get("mode"),
    }


def export_shell(
    source_root: Path,
    dest_dir: Path,
    *,
    url: str | None = None,
    token: str | None = None,
    clean: bool = True,
) -> dict[str, object]:
    """将纯轻量插件外壳复制到 ``dest_dir`` 并执行隔离校验。"""
    source_root = source_root.resolve()
    dest_dir = dest_dir.resolve()
    if dest_dir == source_root:
        raise ValueError("dest_dir must not be the source repository root")
    if clean and dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    for rel in SHELL_FILES:
        src = source_root / rel
        if not src.exists():
            if rel == "LICENSE":
                continue
            raise FileNotFoundError(f"required shell file missing: {src}")
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel == "plugin.toml":
            rewritten = _shell_manifest(
                src.read_text(encoding="utf-8"),
                url=url,
                token=token,
            )
            dst.write_text(rewritten, encoding="utf-8")
        else:
            shutil.copy2(src, dst)

    for rel_dir in SHELL_OPTIONAL_DIRS:
        src_dir = source_root / rel_dir
        if src_dir.is_dir():
            dst_sub = dest_dir / rel_dir
            shutil.copytree(
                src_dir,
                dst_sub,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "node_modules"),
            )

    # 写一份极简零依赖 pyproject.toml，供宿主包工具识别元数据且不拉任何第三方依赖。
    manifest = tomllib.loads((dest_dir / "plugin.toml").read_text(encoding="utf-8"))
    plugin_meta = manifest.get("plugin") or {}
    pkg_name = str(plugin_meta.get("id") or "neko_anyadance_body")
    pkg_ver = str(plugin_meta.get("version") or "0.1.0")
    (dest_dir / "pyproject.toml").write_text(
        f'[project]\n'
        f'name = "{pkg_name}"\n'
        f'version = "{pkg_ver}"\n'
        f'description = "Lightweight N.E.K.O plugin shell for standalone VRC Body backend"\n'
        f'requires-python = ">=3.11"\n'
        f'dependencies = []\n',
        encoding="utf-8",
    )

    return verify_shell_isolation(dest_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export standalone lightweight N.E.K.O plugin shell")
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="输出目录（默认 build/neko_anyadance_body_shell）",
    )
    parser.add_argument("--url", type=str, default=None, help="覆盖 plugin.toml [backend].url")
    parser.add_argument("--token", type=str, default=None, help="覆盖 plugin.toml [backend].token")
    parser.add_argument("--build", action="store_true", help="使用 N.E.K.O 官方打包器生成轻量 .neko-plugin 包")
    parser.add_argument("--host", type=Path, default=None, help="N.E.K.O 宿主源码目录（--build 时必填）")
    parser.add_argument("--no-clean", action="store_true", help="保留目标目录中的已有无关文件")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    dest = args.dest if args.dest is not None else (root / "build" / "neko_anyadance_body_shell")
    summary = export_shell(
        root,
        dest,
        url=args.url,
        token=args.token,
        clean=not args.no_clean,
    )

    if args.build:
        if args.host is None:
            parser.error("--build requires --host pointing to N.E.K.O root")
        os.environ["PYTHONIOENCODING"] = "utf-8"
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        sys.path[:0] = [str(args.host.resolve()), str(args.host.resolve() / "plugin")]
        from neko_plugin_cli.core import build_plugin, inspect_package

        manifest = tomllib.loads((dest / "plugin.toml").read_text(encoding="utf-8"))
        pkg_id = str(manifest["plugin"]["id"])
        pkg_ver = str(manifest["plugin"]["version"])
        raw_out = root / "dist" / f"{pkg_id}-{pkg_ver}-thin-shell-raw.neko-plugin"
        out_file = root / "dist" / f"{pkg_id}-{pkg_ver}-thin-shell.neko-plugin"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        build_plugin(dest, out_file=raw_out)
        # 去掉自动生成的默认 profile，避免导入已有宿主配置时触发 profile 冲突。
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from profile_safe import omit_default_profile

        omit_default_profile(raw_out, out_file)
        try:
            raw_out.unlink()
        except OSError:
            pass
        inspected = inspect_package(out_file)
        summary["package"] = str(out_file)
        summary["package_bytes"] = out_file.stat().st_size
        summary["payload_hash_verified"] = bool(inspected.payload_hash_verified)
        summary["profile_names"] = list(inspected.profile_names or ())

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
