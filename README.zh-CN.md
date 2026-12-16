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
    <a href="docs/TierANNS_Fast27.pdf"><strong>📄 论文（PDF）</strong></a> •
    <a href="#setup">快速开始</a> •
    <a href="#datasets">数据集</a> •
    <a href="#experiments">运行实验</a> •
    <a href="#layout">仓库结构</a> •
    <a href="#citation">论文引用</a> •
    <a href="README.md">English</a>
  </p>
</div>

---

本仓库提供 **TierANNS**（USENIX FAST ’27）的官方实现。TierANNS 面向十亿级向量的磁盘近似最近邻搜索，先利用内存中的导航图和压缩向量筛选候选，再从 NVMe SSD 读取原始向量，按精确距离重排。

## ✨ 论文亮点

[论文](docs/TierANNS_Fast27.pdf)在 **SIFT1B、DEEP1B 和 SPACEV1B** 上使用 **64 个 CPU 线程**，将各系统的 **Recall@10 调至 90%** 后比较性能。

- **吞吐量**平均为 PipeANN 的 **1.4 倍**、DiskANN 的 **2 倍**、SPANN 的 **14.4 倍**。
- **平均查询延迟**比 PipeANN 低 **14–32%**，比 DiskANN 低 **45–53%**，比 SPANN 低 **88–95%**。
- **成本效率**以每美元硬件成本能提供的 QPS 衡量，平均为 FusionANNS 的 **1.24 倍**。

---

<a name="setup"></a>

## 🛠️ 安装与快速开始

TierANNS 运行在 x86-64 Linux 上，需要支持 AVX-512F/BW/DQ 的 CPU 和支持直接 I/O 的 NVMe SSD。使用 FP16 路由时还需要 AVX2、F16C 和 FMA。

### 1. 安装依赖

以 Ubuntu 22.04 为例，安装以下编译工具和依赖库。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libboost-system-dev libboost-thread-dev \
  libboost-serialization-dev libboost-regex-dev libboost-filesystem-dev \
  liburing-dev python3-venv numactl
```

### 2. 编译 TierANNS

```bash
git clone https://github.com/CGCL-codes/TierANNS.git
cd TierANNS
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTIERANNS_NATIVE=ON
cmake --build build -j 12
(cd build && ctest --output-on-failure)
```

### 3. 安装 PQ 依赖

构建程序使用 Python 和 Faiss 训练乘积量化（PQ）码本，并对基向量编码。如果已有索引或[配套的 PQ 文件](docs/datasets.md#pq-and-index-files)，可直接前往[数据准备与索引构建](#datasets)。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r tools/requirements.txt
```

### 4. 用小数据集验证安装

激活 Python 环境后，在仓库根目录运行端到端测试。测试会自动生成 4,096 条向量，完成索引构建和查询，无需下载数据集。

```bash
python3 tests/pq_build_test.py build/tieranns
```

---

<a name="datasets"></a>

## 🗄️ 数据准备与索引构建

选择 [SIFT1B](configs/sift1b.ini)、[DEEP1B](configs/deep1b.ini) 或 [SPACEV1B](configs/spacev1b.ini) 的配置文件。按[数据集指南](docs/datasets.md#input-files)将文件放在 SSD 上，或修改 `[dataset]` 中的路径。相对路径以 INI 文件所在目录为基准。

> [!IMPORTANT]
> 构建时需要将全部基向量加载到内存中。请先查看[内存与存储空间估算](docs/datasets.md#resource-planning)，并将 `index_directory` 指向新目录。

在仓库根目录设置 `config`，在同一终端中执行后续命令。切换数据集时只需更换配置文件路径。

```bash
config=configs/sift1b.ini
export OMP_NUM_THREADS=64 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
build/tieranns build "$config"
```

`build` 会准备 PQ 文件、构建 Head 图和倒排表，并按配置生成 SSD 重布局文件。如果已有配套的 PQ 码本和编码文件，校验通过后程序会直接复用。

> [!TIP]
> 如果希望构建完成后立即运行搜索实验，可将上面的最后一条命令换成 `build/tieranns build-search "$config"`。

---

<a name="experiments"></a>

## 🚀 运行实验

### CPU 搜索

将 `config` 指向构建时的配置文件，即可搜索已有索引。

```bash
build/tieranns search "$config"
```

默认配置使用 **64 个线程**，每条查询返回 **10 个近邻**。程序共测量三轮，每轮开始前都会预热。索引加载、预热、召回率计算和结果写入均不计入 QPS。

### GPU 加速搜索（可选）

TierANNS 的 CUDA 搜索借鉴了 [FusionANNS（USENIX FAST '25）](https://www.usenix.org/conference/fast25/presentation/tian-bing) 中的 CPU–GPU 协同筛选方法。GPU 构建距离表并计算 PQ 距离，CPU 负责图搜索、剪枝和 SSD 精确重排。

安装 CUDA Toolkit 后，可编译 GPU 版本并直接搜索同一份索引。

```bash
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DTIERANNS_NATIVE=ON -DTIERANNS_CUDA=ON
cmake --build build-gpu -j 12
build-gpu/tieranns search "$config" --gpu
```

省略 `--gpu` 即可使用 CPU SIMD 路径。设备选择和显存使用方式见 [GPU 搜索指南](docs/datasets.md#gpu-search)。

### 结果与调参

- `metrics.csv` 记录每轮的[并列感知 Recall@10](docs/datasets.md#recall-at-k)、QPS、延迟分位数和 SSD I/O 次数。
- `neighbors.bin` 保存最后一轮的近邻 ID 和平方 L2 距离。

按[目标召回率](docs/datasets.md#tuning-for-a-target-recall)调整 `[search]` 中的 `head_candidates`（从导航图检索的 Head 数量）和 `rerank_candidates`（使用原始向量精确重排的候选预算）。再次搜索同一份索引前，请先保存上一轮的输出文件。

---

<a name="layout"></a>

## 📁 仓库结构

```text
TierANNS/
├── configs/            # SIFT1B、DEEP1B 和 SPACEV1B 配置
├── docs/
│   ├── TierANNS_Fast27.pdf
│   └── datasets.md     # 数据格式、资源估算与调参指南
├── include/tieranns/   # 索引、搜索和评测接口
├── src/                # 索引构建、CPU 和 CUDA 搜索及 SSD I/O
├── tests/              # 单元测试与端到端测试
├── tools/              # PQ 训练和编码
└── third_party/        # SPTAG 和 Zstandard
```

---

<a name="citation"></a>

## 📖 论文引用

如果您的研究使用了 TierANNS，请引用以下两篇论文。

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

## 🙏 致谢

TierANNS 的[索引后端](third_party/sptag/ORIGIN.md)基于 [Microsoft SPTAG](https://github.com/microsoft/SPTAG) 修改，PQ 训练和编码使用 [Faiss](https://github.com/facebookresearch/faiss)。感谢两个项目的作者和维护者。

## 📄 许可

TierANNS 采用 [MIT 许可证](LICENSE)。[SPTAG](third_party/sptag/LICENSE) 和 [Zstandard](third_party/zstd/LICENSE) 保留各自的许可证。
