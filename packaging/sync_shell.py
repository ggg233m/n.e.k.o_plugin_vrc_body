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
    "vrc_body_sdk.py",
    "chatbox_relay.py",
    "plugin_config.py",
    "frame_budget.py",
    "instructions.py",
    "motion_tag_relay.py",
    "tool_defs.py",
    "world_salience.py",
    "plugin.toml",
    "pyproject.toml",
    "ui/panel.tsx",
    "LICENSE",
)

PLUGIN_DIR = Path("integrations") / "neko"

SDK_MODULE = Path("sdk/python/vrc_body_sdk.py")


def plugin_sdk_source(root: Path) -> str:
    """独立插件目录随附 SDK 的副本，唯一维护源在 sdk/python/。"""
    return (
        "# 由 packaging/sync_shell.py --sync-sdk 从 sdk/python/vrc_body_sdk.py 生成，请勿直接编辑。\n"
        + (root / SDK_MODULE).read_text(encoding="utf-8")
    )


def sync_sdk(root: Path, *, check: bool = False) -> None:
    target = root / PLUGIN_DIR / SDK_MODULE.name
    expected = plugin_sdk_source(root)
    if target.is_file() and target.read_text(encoding="utf-8") == expected:
        return
    if check:
        raise ValueError("插件内 SDK 缺失或已过期，请执行 python packaging/sync_shell.py --sync-sdk")
    target.write_text(expected, encoding="utf-8")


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


def _shell_manifest(toml_text: str, *, url: str | None, token: str | None) -> str:
    """导出时只修改副本中的连接选项，保留工具声明和注释。"""
    expected = tomllib.loads(toml_text)
    changes = {"url": url, "token": token}
    for key, value in changes.items():
        if value is None:
            continue
        expected["backend"][key] = value
        replacement = json.dumps(value, ensure_ascii=False)
        # 替换范围限制在 [backend]，避免改动其他同名键。
        pattern = rf"(?m)(^\[backend\]\s*\n(?:^(?!\[).*\n)*?^{key}\s*=\s*).*$"
        toml_text = re.sub(pattern, lambda match: match[1] + replacement, toml_text, count=1)
    if tomllib.loads(toml_text) != expected:
        raise ValueError("未能正确覆盖插件连接参数")
    return toml_text


def verify_shell_isolation(shell_dir: Path) -> dict[str, object]:
    """静态校验导出的插件外壳不含任何后端运行体或第三方重依赖导入。"""
    for rel in SHELL_FILES:
        if not (shell_dir / rel).is_file():
            raise FileNotFoundError(f"插件缺少必要文件 {rel}")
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
    project = tomllib.loads((shell_dir / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    if (project["name"], project["version"]) != (manifest["plugin"]["id"], manifest["plugin"]["version"]):
        raise ValueError("插件项目名称或版本与 plugin.toml 不一致")
    if project["dependencies"]:
        raise ValueError("轻量插件不能引入服务端运行依赖")
    backend_cfg = manifest.get("backend") or {}
    if backend_cfg.get("mode") != "external":
        raise RuntimeError("轻量插件要求 backend.mode 为 external")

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
    # 兼容原先传仓库根目录的调用，也允许直接从独立插件工程导出。
    source_root = source_root.resolve()
    if (source_root / PLUGIN_DIR).is_dir():
        sync_sdk(source_root, check=True)
        source_root = (source_root / PLUGIN_DIR).resolve()
    dest_dir = dest_dir.resolve()
    if dest_dir.is_relative_to(source_root) or source_root.is_relative_to(dest_dir):
        raise ValueError("导出目录与插件源码目录不能重叠")
    verify_shell_isolation(source_root)
    if clean and dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    for rel in SHELL_FILES:
        src = source_root / rel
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
    parser.add_argument("--sync-sdk", action="store_true", help="只更新独立插件随附的 Python SDK 副本")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.sync_sdk:
        if args.dest or args.build or args.url is not None or args.token is not None or args.host or args.no_clean:
            parser.error("--sync-sdk 需单独运行")
        sync_sdk(root)
        print(f"已同步 {root / PLUGIN_DIR / SDK_MODULE.name}")
        return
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
