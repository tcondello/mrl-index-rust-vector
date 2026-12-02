"""Type stubs for mrl_index."""

from __future__ import annotations

from typing import Sequence, overload
import numpy as np
import numpy.typing as npt

__version__: str

class MrlIndex:
    """Zero-config local-first Matryoshka vector index (PaxBlock64 v2 + Int8 Stage-2 + FSST)."""

    @classmethod
    def build(
        cls,
        path: str,
        vectors: npt.NDArray[np.float32] | npt.NDArray[np.float16],
        texts: Sequence[str] | None = None,
        nlist: int | None = None,
    ) -> MrlIndex:
        """Build a new index from a 2D (N, D) float32/float16 NumPy array.

        Fits mandatory orthogonal SVD rotation (`rotation.f32`) with auto-rank
        `stage2_dims`, encodes `PaxBlock64` v2 + `Int8` `ParallelPread` Stage-2,
        and optionally compresses `texts` with per-passage FSST.
        """
        ...

    @classmethod
    def open(cls, path: str) -> MrlIndex:
        """Open an existing index directory (instant mmap / ParallelPread load)."""
        ...

    def add(
        self,
        vectors: npt.NDArray[np.float32] | npt.NDArray[np.float16],
        texts: Sequence[str] | None = None,
    ) -> list[int]:
        """Live-append a 2D (M, D) float32/float16 batch into the WAL delta buffer."""
        ...

    @overload
    def search(
        self,
        query: npt.NDArray[np.float32] | npt.NDArray[np.float16],
        k: int = 10,
        nprobe: int = 64,
        shortlist: int = 1024,
    ) -> (
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]
        | tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], list[str]]
        | tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], list[list[str]]]
    ): ...

    def search(
        self,
        query: npt.NDArray[np.float32] | npt.NDArray[np.float16],
        k: int = 10,
        nprobe: int = 64,
        shortlist: int = 1024,
    ) -> (
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]
        | tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], list[str]]
        | tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], list[list[str]]]
    ):
        """Search with a 1D (D,) single query or 2D (Q, D) batch query.

        Returns `(ids, scores)` or `(ids, scores, texts)` when passages were stored.
        """
        ...

    def len(self) -> int:
        """Return total number of live vectors (base IVF + WAL delta)."""
        ...

    def __len__(self) -> int: ...

    @property
    def dims(self) -> int:
        """Input embedding dimensionality `D`."""
        ...

    @property
    def stage2_dims(self) -> int:
        """Effective Stage-2 dimensionality (auto-ranked via SVD)."""
        ...
