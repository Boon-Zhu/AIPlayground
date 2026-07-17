"""Blendshape 数据集：真实数据加载 + 合成数据生成。

数据文件形状约定：.npy/.pt 存储 (T, 52)（决议 #21）。
变长序列使用滑动窗口处理（决议 #13）。
合成数据使用正弦波叠加 + 噪声（决议 #5），seed 可配置（决议 #12）。
"""

import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class BlendshapeDataset(Dataset[torch.Tensor]):
    """从 .npy/.pt 文件加载真实 Blendshape 序列。

    变长序列使用滑动窗口处理（窗口 T=seq_len, stride=stride, 50% overlap），
    短序列 zero-pad 到 seq_len（决议 #13）。
    文件形状约定为 (T, 52)（决议 #21）。
    """

    def __init__(
        self,
        data_dir: str,
        seq_len: int = 90,
        stride: int = 45,
    ) -> None:
        """
        Args:
            data_dir: 包含 .npy 和 .pt 文件的数据目录。
            seq_len: 滑动窗口长度（帧数），默认 90（3 秒 @ 30 FPS）。
            stride: 滑动窗口步长（帧数），默认 45（50% overlap）。
        """
        self.seq_len = seq_len
        self.stride = stride

        # 收集所有数据文件
        self.files: list[str] = sorted(
            glob.glob(os.path.join(data_dir, "*.npy"))
            + glob.glob(os.path.join(data_dir, "*.pt"))
        )
        if not self.files:
            raise FileNotFoundError(f"在 {data_dir} 中未找到 .npy 或 .pt 文件")

        # 预计算所有窗口索引: (file_idx, start_frame)
        self.windows: list[tuple[int, int]] = []
        self._file_cache: dict[int, np.ndarray] = {}

        for file_idx, filepath in enumerate(self.files):
            data = self._load(filepath)
            T = data.shape[0]
            if T >= seq_len:
                # 从头开始按 stride 滑动
                for start in range(0, T - seq_len + 1, stride):
                    self.windows.append((file_idx, start))
                # 如果最后一个窗口不能覆盖尾部，追加尾部窗口
                last_start = (T - seq_len) // stride * stride
                remainder = T - last_start - seq_len
                if remainder > 0:
                    self.windows.append((file_idx, T - seq_len))
            else:
                # 短序列：仅一个窗口（zero-pad）
                self.windows.append((file_idx, 0))

    def _load(self, filepath: str) -> np.ndarray:
        """加载单个数据文件，返回 (T, 52) 的 NumPy 数组。"""
        if filepath.endswith(".npy"):
            data = np.load(filepath)
        else:
            data = torch.load(filepath, weights_only=True)
            if isinstance(data, torch.Tensor):
                data = data.numpy()
            else:
                data = np.asarray(data)

        # 校验数据形状为 (T, 52)，防止转置错误（决议 #21）
        if data.ndim != 2 or data.shape[1] != 52:
            raise ValueError(
                f"数据文件 {filepath} 形状为 {data.shape}，期望 (T, 52)。"
                f" 请检查 blendshape_extract.py 输出格式。"
            )
        return data

    def _get_file(self, file_idx: int) -> np.ndarray:
        """带缓存的文件加载。"""
        if file_idx not in self._file_cache:
            self._file_cache[file_idx] = self._load(self.files[file_idx])
        return self._file_cache[file_idx]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Returns:
            Blendshape 窗口 (seq_len, 52) 的 FloatTensor。
        """
        file_idx, start = self.windows[idx]
        data = self._get_file(file_idx)
        window = data[start : start + self.seq_len]  # (window_len, 52)

        # 短序列 zero-pad
        actual_len = window.shape[0]
        if actual_len < self.seq_len:
            pad_width = ((0, self.seq_len - actual_len), (0, 0))
            window = np.pad(window, pad_width, mode="constant", constant_values=0.0)

        return torch.from_numpy(window.copy()).float()


class SyntheticBlendshapeDataset(Dataset[torch.Tensor]):
    """合成 Blendshape 数据集：正弦波叠加 + 高斯噪声。

    每帧为 52 维独立正弦波（随机频率、相位、振幅）+ 独立高斯噪声。
    不做通道间相关性建模（决议 #5）。
    seed 由构造函数参数传入，确保测试可复现（决议 #12）。
    """

    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 90,
        noise_std: float = 0.02,
        seed: int = 42,
    ) -> None:
        """
        Args:
            num_samples: 生成样本数。
            seq_len: 每样本帧数，必须能被 3 整除。
            noise_std: 高斯噪声标准差。
            seed: 随机种子，确保确定性。
        """
        if seq_len % 3 != 0:
            raise ValueError(f"seq_len={seq_len} 必须能被 3 整除（3× 时间压缩要求）")

        self.num_samples = num_samples
        self.seq_len = seq_len
        self.noise_std = noise_std
        self.seed = seed

        rng = np.random.RandomState(seed)

        # 预生成所有样本
        self.data: list[torch.Tensor] = []
        t = np.linspace(0, 4 * np.pi, seq_len)  # (T,)

        for _ in range(num_samples):
            # 每通道独立的正弦波参数
            freqs = rng.uniform(0.5, 3.0, size=(52,))  # (52,)
            phases = rng.uniform(0, 2 * np.pi, size=(52,))  # (52,)
            amps = rng.uniform(0.3, 0.7, size=(52,))  # (52,)

            # 生成信号: amps * sin(freqs * t + phases) → (52, T)
            signal = amps[:, None] * np.sin(
                freqs[:, None] * t[None, :] + phases[:, None]
            )

            # 添加噪声
            noise = rng.normal(0, noise_std, signal.shape)
            sample = signal + noise  # (52, T)

            # Clip 到 [0, 1]
            sample = np.clip(sample, 0.0, 1.0)

            # 转置为 (T, 52)
            sample = sample.T

            self.data.append(torch.from_numpy(sample.copy()).float())

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Returns:
            Blendshape 序列 (seq_len, 52) 的 FloatTensor，值域 [0, 1]。
        """
        return self.data[idx]
