# Linux `io_uring` + 4 KiB Alignment Cold-NVMe Benchmark (`6.41M` English Wikipedia)

- **Hardware:** `2× Intel Xeon @ 2.30 GHz` (AVX2/FMA/F16C), `7.8 GiB` RAM, Linux `6.18.57`, `vda` virtio-blk SSD (`SCHED=none`)
- **Dataset:** `astr010/enwiki-embeddinggemma2-mrl-index` (`N = 6,407,418`, `d = 768`, auto-rank `stage2_dims = 512`, `516 B/vec`, `sl = 1024`)
- **Disk:** Vectors `3.610 GiB` (`stage2.bin` `3.079 GiB`) | Text (`FSST`) `2.995 GiB`
- **Cold Cache:** Evicted before every Cold pass via `posix_fadvise(POSIX_FADV_DONTNEED)` and verified `0.00%` residency via `mincore()`.
- **Cold Open:** `5,274.0 ms` (warm open `1,096.7 ms`) | **Clean Query RSS:** `442.4 MiB` (`0.43 GiB`)

## 1. `nprobe = 64, sl = 1024` (`target-cpu=native` AVX2/FMA)

| Backend | Cache | `R@10` (`R@100`) | `stage2_ms` (p50 / p99) | Total ms (p50 / p99) | `1 QPS` (p50 / p99) | `10 QPS` (p50 / p99) | `Max QPS` (best `c`, p99) | Query RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ParallelPread` | Cold | `0.8250` (`0.7250`) | `624.04 / 1048.08` | `628.04 / 1049.06` | `718.19 / 768.69 ms` | `704.07 / 804.03 ms` | `1.8` (`c=4`, `4559.95 ms`) | `447 MiB` |
| `ParallelPread` | Warm | `0.8250` (`0.7250`) | `1.52 / 12.83` | `4.00 / 16.00` | `13.41 / 13.68 ms` | `11.75 / 18.84 ms` | `281.9` (`c=4`, `61.90 ms`) | `447 MiB` |
| `io_uring` (Step A) | Cold | `0.8250` (`0.7250`) | **`133.16 / 206.06`** (`4.69×`/`5.09×`) | **`136.57 / 210.07`** | **`134.60 / 140.59 ms`** | **`134.79 / 176.21 ms`** | **`10.4`** (`c=4`, `1890.10 ms`) | `448 MiB` |
| `io_uring` (Step A) | Warm | `0.8250` (`0.7250`) | `7.23 / 10.58` | `9.59 / 13.31` | `10.77 / 12.10 ms` | `9.70 / 10.81 ms` | **`303.8`** (`c=4`, `24.00 ms`) | `448 MiB` |
| `io_uring` + Lookahead (Step B) | Cold | `0.8250` (`0.7250`) | `142.18 / 226.52` | `144.01 / 233.34` | `169.36 / 263.16 ms` | `152.84 / 358.52 ms` | `9.7` (`c=2`, `631.49 ms`) | `448 MiB` |
| `io_uring` + Lookahead (Step B) | Warm | `0.8250` (`0.7250`) | `5.84 / 10.73` | `9.37 / 18.14` | `11.72 / 25.60 ms` | `15.06 / 78.06 ms` | `283.0` (`c=4`, `23.63 ms`) | `449 MiB` |

## 2. Step C Reference Microbench (`512 B/vec` 4 KiB-Aligned, `0.00%` Split-Page Reads)

| Backend | Cache | Split-4KiB Reads | `R@10` (`R@100`) | `stage2_ms` (p50 / p99) | `Max QPS` (best `c`) | Query RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `iouring+aligned512` | Cold | `0.00%` | `0.8250` (`0.7250`) | `178.88 / 532.08` | `9.5` (`c=2`, `5.3×` vs Pread) | `472 MiB` |
| `lookahead+aligned512` | Cold | `0.00%` | `0.8250` (`0.7250`) | `151.63 / 332.05` | **`14.9`** (`c=4`, **`8.3×`** vs Pread) | `473 MiB` |
