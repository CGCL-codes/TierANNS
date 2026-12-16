<div align="center">
  <img src="docs/assets/tieranns.svg" alt="TierANNS" width="400">

  <p><strong>Fast and Cost-Efficient Approximate Nearest Neighbor Search for Billion-Scale Vectors</strong></p>

  <p>
    <a href="https://www.usenix.org/conference/fast27"><img alt="USENIX FAST '27" src="https://img.shields.io/badge/USENIX-FAST%20%2727-1565C0.svg"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-089184.svg"></a>
    <a href="CMakeLists.txt"><img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg"></a>
    <a href="docs/datasets.md#search-settings"><img alt="io_uring and Linux AIO" src="https://img.shields.io/badge/I%2FO-io__uring%20%7C%20AIO-7053BE.svg"></a>
    <a href="docs/datasets.md#gpu-search"><img alt="Optional CUDA support" src="https://img.shields.io/badge/CUDA-optional-568401.svg"></a>
  </p>

  <p>
    <a href="docs/TierANNS_Fast27.pdf"><strong>📄 Paper (PDF)</strong></a> •
    <a href="#setup">Quick Start</a> •
    <a href="#datasets">Datasets</a> •
    <a href="#experiments">Experiments</a> •
    <a href="#layout">Repository Layout</a> •
    <a href="#citation">Citation</a> •
    <a href="README.zh-CN.md">简体中文</a>
  </p>
</div>

---

This is the official implementation of **TierANNS** (USENIX FAST ’27), an on-disk approximate nearest neighbor search system for billion-scale datasets. TierANNS uses a graph and compressed vectors in memory to narrow the search, then reads the original vectors from an NVMe SSD for exact reranking.

## ✨ Highlights

The [paper](docs/TierANNS_Fast27.pdf) evaluates TierANNS on **SIFT1B, DEEP1B, and SPACEV1B** with **64 CPU threads** at **90% Recall@10**.

- **Throughput** averaged **1.4×** that of PipeANN, **2×** that of DiskANN, and **14.4×** that of SPANN.
- **Mean query latency** fell by **14–32%** relative to PipeANN, **45–53%** relative to DiskANN, and **88–95%** relative to SPANN.
- **Cost efficiency** averaged **1.24×** that of FusionANNS, measured in queries per second per dollar of hardware cost.

---

<a name="setup"></a>

## 🛠️ Installation & Quick Start

TierANNS runs on x86-64 Linux with AVX-512F/BW/DQ and an NVMe SSD that supports direct I/O. FP16 routing also requires AVX2, F16C, and FMA.

### 1. Install dependencies

On Ubuntu 22.04, install the build tools and libraries.

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libboost-system-dev libboost-thread-dev \
  libboost-serialization-dev libboost-regex-dev libboost-filesystem-dev \
  liburing-dev python3-venv numactl
```

### 2. Build TierANNS

```bash
git clone https://github.com/CGCL-codes/TierANNS.git
cd TierANNS
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTIERANNS_NATIVE=ON
cmake --build build -j 12
(cd build && ctest --output-on-failure)
```

### 3. Install PQ dependencies

The builder uses Python and Faiss to train a product quantization (PQ) codebook and encode the base vectors. If you already have an index or [precomputed PQ files](docs/datasets.md#pq-and-index-files), you can skip to [dataset preparation](#datasets).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r tools/requirements.txt
```

### 4. Try a small dataset

With the Python environment active, run the end-to-end test from the repository root. It generates 4,096 vectors, builds an index, and queries it without downloading a dataset.

```bash
python3 tests/pq_build_test.py build/tieranns
```

---

<a name="datasets"></a>

## 🗄️ Datasets & Index Preparation

Choose a configuration for [SIFT1B](configs/sift1b.ini), [DEEP1B](configs/deep1b.ini), or [SPACEV1B](configs/spacev1b.ini). Follow the [dataset guide](docs/datasets.md#input-files) to place the files on SSD or edit the paths in `[dataset]`. Relative paths resolve from the INI file’s directory.

> [!IMPORTANT]
> The builder loads the full base dataset into RAM. Check the [memory and storage estimates](docs/datasets.md#resource-planning) and choose a fresh `index_directory` before building.

Set `config` to the file for your dataset. Run the following commands in the same shell from the repository root.

```bash
config=configs/sift1b.ini
export OMP_NUM_THREADS=64 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
build/tieranns build "$config"
```

The `build` command prepares the PQ files, constructs the Head graph and posting lists, and creates the configured SSD layout. It reuses a matching pair of PQ files after validating them.

> [!TIP]
> To build and immediately benchmark a new index, use `build/tieranns build-search "$config"` in place of the final command above.

---

<a name="experiments"></a>

## 🚀 Running Experiments

### CPU search

Set `config` to the INI file you used to build the index, then run the search.

```bash
build/tieranns search "$config"
```

The supplied configurations use **64 threads** and return **10 neighbors** per query. Each of the three measured runs follows a warmup. Index loading, warmup, recall evaluation, and result serialization are outside the QPS timer.

### Optional GPU search

The CUDA backend draws on the CPU–GPU filtering approach described in [FusionANNS (USENIX FAST '25)](https://www.usenix.org/conference/fast25/presentation/tian-bing). The GPU builds distance tables and scores PQ codes. The CPU handles graph traversal, pruning, and SSD reranking.

With the CUDA Toolkit installed, build the GPU backend and search the same index.

```bash
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DTIERANNS_NATIVE=ON -DTIERANNS_CUDA=ON
cmake --build build-gpu -j 12
build-gpu/tieranns search "$config" --gpu
```

Omit `--gpu` to use CPU SIMD. See the [GPU search guide](docs/datasets.md#gpu-search) for device selection and memory usage.

### Results and tuning

- `metrics.csv` records [tie-aware Recall@10](docs/datasets.md#recall-at-k), QPS, latency percentiles, and SSD I/O counts for each run.
- `neighbors.bin` stores neighbor IDs and squared L2 distances from the final run.

To [tune for a target recall](docs/datasets.md#tuning-for-a-target-recall), adjust `head_candidates` (Heads retrieved from the graph) and `rerank_candidates` (original vectors to rerank) in `[search]`. Save the output files before rerunning the benchmark on the same index.

---

<a name="layout"></a>

## 📁 Repository Layout

```text
TierANNS/
├── configs/            # SIFT1B, DEEP1B, and SPACEV1B configurations
├── docs/
│   ├── TierANNS_Fast27.pdf
│   └── datasets.md     # Data formats, resource planning, and tuning
├── include/tieranns/   # Index, search, and evaluation interfaces
├── src/                # Index builder, CPU and CUDA search, and SSD I/O
├── tests/              # Unit and end-to-end tests
├── tools/              # PQ training and encoding
└── third_party/        # SPTAG and Zstandard
```

---

<a name="citation"></a>

## 📖 Cite Our Papers

If you use TierANNS in your research, please cite the following papers.

```bibtex
@inproceedings{fast27tieranns,
  author = {Yuhang Tang and Bing Tian and Haikun Liu and Zhuohui Duan and Shuhao Zhang and Fubing Mao and Qi Chen and Jiyun Lv and Xiaofei Liao and Hai Jin},
  title = {{TierANNS}: Fast and Cost-Efficient Approximate Nearest Neighbor Search for Billion-Scale Vectors},
  booktitle = {25th USENIX Conference on File and Storage Technologies (FAST 27)},
  year = {2027},
  address = {Renton, WA},
  publisher = {USENIX Association}
}

@inproceedings{fast25fusionanns,
  author = {Bing Tian and Haikun Liu and Yuhang Tang and Shihai Xiao and Zhuohui Duan and Xiaofei Liao and Hai Jin and Xuecang Zhang and Junhua Zhu and Yu Zhang},
  title = {Towards High-throughput and Low-latency Billion-scale Vector Search via {CPU/GPU} Collaborative Filtering and Re-ranking},
  booktitle = {23rd USENIX Conference on File and Storage Technologies (FAST 25)},
  year = {2025},
  address = {Santa Clara, CA},
  pages = {171--185},
  publisher = {USENIX Association},
  url = {https://www.usenix.org/conference/fast25/presentation/tian-bing}
}
```

## 🙏 Acknowledgments

TierANNS uses a [modified indexing backend](third_party/sptag/ORIGIN.md) from [Microsoft SPTAG](https://github.com/microsoft/SPTAG) and [Faiss](https://github.com/facebookresearch/faiss) for PQ training and encoding. We thank the authors and maintainers of both projects.

## 📄 License

TierANNS is released under the [MIT license](LICENSE). [SPTAG](third_party/sptag/LICENSE) and [Zstandard](third_party/zstd/LICENSE) retain their original licenses.
