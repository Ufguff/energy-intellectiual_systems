"""Источники данных для DL: полный набор в памяти и поток шардов с диска."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from energy.data import FEATURES, TARGETS

FEATURE_DIM = len(FEATURES)
TARGET_DIM = len(TARGETS)
PARTS = ("train", "val", "test")


def to_arrays(data: dict) -> dict:
    return {
        part: (
            data[f"X_{part}"].to_numpy(dtype=np.float64),
            data[f"y_{part}"].to_numpy(dtype=np.float64),
        )
        for part in PARTS
    }


class FeatureScaler:
    """Стандартизация по накопленным суммам, без хранения всех строк."""

    def __init__(self, eps: float = 1e-8):
        self.eps = float(eps)
        self.n_ = 0
        self.sum_ = None
        self.sumsq_ = None

    def partial_fit(self, X) -> "FeatureScaler":
        X = np.asarray(X, dtype=np.float64)
        if self.sum_ is None:
            self.sum_ = np.zeros(X.shape[1])
            self.sumsq_ = np.zeros(X.shape[1])
        self.n_ += len(X)
        self.sum_ += X.sum(axis=0)
        self.sumsq_ += (X**2).sum(axis=0)
        return self

    def finalize(self) -> "FeatureScaler":
        mean = self.sum_ / self.n_
        var = self.sumsq_ / self.n_ - mean**2
        self.mean_ = mean
        self.std_ = np.sqrt(np.maximum(var, self.eps))
        return self

    def transform(self, X) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_


def write_shards(arrays: dict, directory: Path, chunk_size: int) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.npy"):
        old.unlink()
    paths = {}
    for part in PARTS:
        X, y = arrays[part]
        block = np.hstack([X, y]).astype(np.float32)
        paths[part] = []
        for i in range(0, len(block), chunk_size):
            path = directory / f"{part}_{i // chunk_size:04d}.npy"
            np.save(path, block[i : i + chunk_size])
            paths[part].append(path)
    return paths


def scaler_from_full(X) -> FeatureScaler:
    return FeatureScaler().partial_fit(X).finalize()


def scaler_from_shards(paths: list[Path]) -> FeatureScaler:
    scaler = FeatureScaler()
    for path in paths:
        scaler.partial_fit(np.load(path)[:, :FEATURE_DIM])
    return scaler.finalize()


class ShardDataset(IterableDataset):
    """Читает по одному шарду за проход, память не зависит от объёма."""

    def __init__(
        self, paths: list[Path], scaler: FeatureScaler, seed: int, shuffle: bool
    ):
        self.paths = list(paths)
        self.scaler = scaler
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0

    def __iter__(self):
        self.epoch += 1
        rng = np.random.default_rng(self.seed + self.epoch)
        order = (
            rng.permutation(len(self.paths)) if self.shuffle else range(len(self.paths))
        )
        for index in order:
            block = np.load(self.paths[int(index)])
            X = self.scaler.transform(block[:, :FEATURE_DIM]).astype(np.float32)
            y = block[:, FEATURE_DIM:].astype(np.float32)
            if self.shuffle:
                perm = rng.permutation(len(block))
                X, y = X[perm], y[perm]
            for row in range(len(X)):
                yield torch.from_numpy(X[row]), torch.from_numpy(y[row])


def full_loader(
    X, y, scaler: FeatureScaler, batch_size: int, seed: int, shuffle: bool
) -> DataLoader:
    X_scaled = scaler.transform(X).astype(np.float32)
    dataset = TensorDataset(
        torch.from_numpy(X_scaled), torch.from_numpy(np.asarray(y, dtype=np.float32))
    )
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def shard_loader(
    paths: list[Path],
    scaler: FeatureScaler,
    batch_size: int,
    seed: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        ShardDataset(paths, scaler, seed, shuffle),
        batch_size=batch_size,
        num_workers=0,
    )
