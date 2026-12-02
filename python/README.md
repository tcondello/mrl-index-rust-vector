# mrl-index (Python Bindings)

Local-first Matryoshka vector retrieval engine (`PaxBlock64` v2 AVX2 FastScan + auto-rank SVD `Int8` Stage-2 + per-passage `FSST` + live WAL delta).

## Quick Start

```python
import numpy as np
from mrl_index import MrlIndex

vecs = np.random.randn(1024, 768).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
texts = [f"document {i}" for i in range(1024)]

idx = MrlIndex.build("./my_index", vecs, texts=texts)
ids, scores, hits = idx.search(vecs[0], k=5)
print(ids, scores, hits[0])
```
