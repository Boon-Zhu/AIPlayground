"""项目 pytest 临时文件使用磁盘，避免测试检查点占满 WSL 的 /tmp 内存盘。"""

import os
from pathlib import Path

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """保留 pytest 的编号、并发锁和保留策略；显式 basetemp 优先。"""
    if config.option.basetemp is not None:
        return
    root = Path(__file__).resolve().parent / "outputs" / "pytest-tmp"
    root.mkdir(parents=True, exist_ok=True)
    os.environ["PYTEST_DEBUG_TEMPROOT"] = str(root)
