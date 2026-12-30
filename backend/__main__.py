"""在项目根目录运行 python -m backend，直接进入独立模式。"""

from .process import main


if __name__ == "__main__":
    raise SystemExit(main(standalone=True))
