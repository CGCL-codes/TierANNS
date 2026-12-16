# Building and searching the three indexes

[Install TierANNS](../README.md#1-install-dependencies) and run the commands below
from the repository root. Both `build` and `build-search` prepare PQ files
automatically. Activate the [Python environment](../README.md#3-install-pq-dependencies)
when building from raw vectors.

## Input files

Use the base vectors, public queries and corresponding **1B** ground truth
from [Big ANN Benchmarks](https://big-ann-benchmarks.com/neurips21.html).
The [benchmark dataset registry](https://github.com/harsha-simhadri/big-ann-benchmarks/blob/main/benchmark/datasets.py)
uses the names below. Link the downloaded files under these names or edit
the paths in `[dataset]`. Relative paths resolve from the INI file.

| Benchmark key | Directory under the repository | Base file | Query file | Ground truth |
| --- | --- | --- | --- | --- |
| `bigann-1B` | `data/sift1b/` | `base.u8bin` | `queries.u8bin` | `ground_truth.bin` |
| `deep-1B` | `data/deep1b/` | `base.fbin` | `queries.fbin` | `ground_truth.bin` |
| `msspacev-1B` | `data/spacev1b/` | `base.i8bin` | `queries.i8bin` | `ground_truth.bin` |

For example, point `data` at a writable SSD directory before placing files.

```bash
ssd=/path/to/ssd/tieranns
mkdir -p "$ssd"/{sift1b,deep1b,spacev1b}
ln -s "$ssd" data
```

Base and query files begin with two little-endian 32-bit integers giving
row count and dimension, followed by a contiguous row-major matrix.
Ground truth starts with the query count and the number of neighbors per
row, followed by a row-major matrix of distinct int32 IDs per query in
ascending distance order. An optional float32 matrix of squared L2 distances
with the same shape follows the entire ID matrix. Use the same query order
in both files.
Set `ground_truth=` to run throughput measurements without recall evaluation.

### Resource planning

| Dataset | Raw base | PQ codes | Target Head fraction | SSD file used during reranking |
| --- | ---: | ---: | ---: | --- |
| SIFT1B | 128 GB | 32 GB | 12% | `index/SPTAGFusionIndex.bin` |
| DEEP1B | 384 GB | 48 GB | 6% | `base.fbin` |
| SPACEV1B | 100 GB | 25 GB | 12% | `index/SPTAGFusionIndex.bin` |

Sizes use decimal GB and exclude file headers. Allow additional disk space
for Head vectors, the graph, posting IDs and metadata. Each reordered index
also stores a copy of the non-Head vectors with IDs and an owner map. Keep
the original base file available for raw lookups.

The CPU builder loads the full base into memory. During replica assignment
it also allocates 12 bytes per candidate edge, or 96 GB for one billion
vectors with eight replica slots, plus the Head index and working storage.
Run the builds one at a time. Search loads the graph, postings and compact
PQ matrix into DRAM and reads raw records on demand.

## SIFT1B

Use 128-dimensional unsigned bytes. Each PQ code contains 32 indices, one
for each four-coordinate subvector. The [SIFT1B configuration](../configs/sift1b.ini)
groups SSD records by Head. A single read can supply the original vectors
of several candidates in the same block.

```bash
build/tieranns build configs/sift1b.ini
build/tieranns search configs/sift1b.ini
```

## DEEP1B

Use 96-dimensional float32 vectors. Each PQ code contains 48 indices, one
per pair of coordinates. The [DEEP1B configuration](../configs/deep1b.ini)
builds with FP32 vectors. At load time, `fp16_heads=true` converts the routing
matrix to FP16 and releases its FP32 storage before loading PQ codes. Queries
and distance accumulation stay in FP32. Search reranks candidates, including
Heads, using the original base file. Direct reads use 512-byte alignment
where supported and cover the full record even when it spans two sectors.

```bash
build/tieranns build configs/deep1b.ini
build/tieranns search configs/deep1b.ini
```

## SPACEV1B

Use 100-dimensional **signed** bytes for both base and queries. Each PQ code
contains 25 unsigned indices over four-coordinate subvectors. The SIMD scan
keeps the 25-byte row stride. The [SPACEV1B configuration](../configs/spacev1b.ini)
builds a reordered SSD file. The default run uses the first 10,000 queries.
To search all 29,316 public queries, set `query_limit=29316` in `[search]`.

```bash
build/tieranns build configs/spacev1b.ini
build/tieranns search configs/spacev1b.ini
```

## PQ and index files

`build` checks the paths in `[dataset]` before constructing the graph.

- **New PQ files.** Set `pq_codes` and `pq_codebook` to two unused file paths.
  The builder [trains and encodes](../tools/prepare_pq.py) with Faiss using
  `pq_bytes`, `[build].threads`, and `[build].random_seed`. It samples up to
  one million rows, trains 256 centers per subspace and encodes the base in
  batches of 262,144 rows. For integer vectors it rounds the centers to the
  input type before encoding.
- **Existing PQ files.** The builder checks the matrix dimensions, codebook
  type and shape, and file sizes before reuse. Code row *i* must encode
  base row *i* with the supplied codebook. Use a new pair of paths if you
  change the base data, row order, or code width.
- **Incomplete or incompatible files.** The build stops and preserves both
  paths. Supply a matching pair or select two unused paths to generate one.

| File | Contents |
| --- | --- |
| `pq<M>.u8bin` | Two int32 fields (row count, M), then M uint8 values per row |
| `pq<M>.codebook` | SPTAG PQ header in little-endian `<BBiii` format, then centers in subspace, center, coordinate order |
| `index/HeadIndex/` | BKT trees, routing vectors and graph |
| `index/SPTAGHeadVectorIDs.bin` | Local Head IDs mapped to original vector IDs |
| `index/postings.bin` | List lengths and replicated vector IDs |
| `index/SPTAGFusionIndex.bin` | Reordered vector blocks and owner mapping for SIFT1B and SPACEV1B |
| `index/tieranns.ini` | Dataset paths and settings recorded at build time |

The codebook header fields are PQ type `1`, scalar tag (`0` int8, `1` uint8,
`3` float32), M, 256 and dimension/M. Center coordinates have the base scalar type.

`build` selects Head vectors, constructs the BKT graph and assigns up to
eight posting lists to each non-Head vector. With `build_reordered_index=true`
it also writes the SSD layout. Use a fresh `index_directory` for each build.
`build-search` runs both stages in one command. To add a reordered file to an
existing integer index, use `build/tieranns build-reorder CONFIG.ini` and set
`enable_reorder_index=true` for search.

## Search settings

Use the supplied INI files as starting points. Tune the values in `[search]`
on the same index by rerunning `build/tieranns search CONFIG.ini`. The
`head_candidates` setting in `[build]` controls posting assignment during
construction and can stay fixed when tuning search.

| Key | Effect |
| --- | --- |
| `threads` | Worker count, with one active query per worker |
| `head_candidates` | Number of nearest Heads requested from the graph |
| `rerank_candidates` | Candidate budget for reranking. Reordered reads can also resolve other candidates in the same blocks. |
| `neighbors` | Returned K and recall cutoff |
| `max_checks` | Graph traversal budget |
| `query_limit`, `warmup_limit` | Maximum measured and warmup query counts per iteration |
| `iterations` | Number of measured batches |
| `io_backend` | `auto` selects io_uring when available and Linux native AIO otherwise |

### GPU search

Build with [CUDA support](../README.md#optional-gpu-search) and append `--gpu`
to `search` or `build-search`. Both commands use the same index files and INI
settings as CPU search. The flag only affects the search phase.

```bash
CUDA_VISIBLE_DEVICES=0 build-gpu/tieranns search configs/sift1b.ini --gpu
```

TierANNS uses the first visible GPU. At startup it places as many compact PQ
rows as fit in available device memory after reserving workspace. The log
reports `device_rows` and `host_rows`. For rows that stay in host memory,
each worker transfers only the codes needed by its current batch.

The GPU builds the distance table while the CPU traverses the graph. After
boundary pruning, the GPU returns PQ scores in candidate order so the CPU
can start adaptive SSD prefetching as it updates the reranking heap. Check
`pq_backend` in `metrics.csv` to distinguish `cpu` and `cuda` runs. Save the
output files before rerunning a benchmark with the same configuration.

### Tuning for a target recall

For the **90% Recall@10** comparison in the paper, we tuned each dataset
separately. Set `threads=64` and `neighbors=10`. Use the same queries and
ground truth when comparing settings on a given dataset.

1. Run search and check the [`recall` column](#recall-at-k) in `metrics.csv`.
   Save a copy of the CSV after each run.
2. Vary `head_candidates` to change how many posting lists the query explores
   and `rerank_candidates` to change the reranking budget. Keep
   `max_checks >= head_candidates >= rerank_candidates >= neighbors`.
3. Compare mean QPS and mean latency across the three iterations for
   settings that meet the target (`recall >= 0.90`).

Boundary-guided pruning uses the Head budget and posting overlap to select
a prefix for each query.
Adaptive prefetch uses the rerank budget, heap stability and PQ scan progress
to schedule SSD reads. Both run automatically on all three datasets.

On multi-socket servers, try
`numactl --interleave=all build/tieranns search CONFIG.ini` for interleaved memory placement.

The default run warms up on up to 10,000 queries before each of three
measured batches of up to 10,000 queries. QPS divides the measured query
count by wall time from worker launch through join. The timer includes
routing, pruning, PQ scoring, SSD I/O and reranking. Index loading, warmup,
recall evaluation and output serialization happen outside the timer.

`metrics.csv` contains one row per iteration with recall, QPS, latency
percentiles, stage times, pruning and I/O counters.
`neighbors.bin` stores the final iteration. Two int32 fields (query count,
K) precede K pairs of int32 ID and float32 squared L2 distance per query.

### Recall at K

All three datasets use tie-aware Recall@K by default. For each query, let
`d` be the distance at rank K and `m` the number of records strictly closer
than `d`. Each of those `m` records needs its own matching ID. Any record
at distance `d` can fill one of the remaining `K - m` slots.

For example, with K = 3 and reference distances 1, 4, 4, 4, the closest
record and any two at distance 4 earn full credit. Returning three at
distance 4 earns 2/3. Each ID counts once. Different IDs with identical
vectors are separate records.

| CSV field | Meaning |
| --- | --- |
| `recall` | Mean of `(closer hits + min(tied hits, K - m)) / K` over queries |
| `id_recall` | Mean fraction of the first K reference IDs returned |
| `perfect_query_fraction` | Fraction of queries earning full tie-aware credit |

When distances are supplied, the evaluator includes all IDs tied at rank K
in the reference row, including those beyond K. If the row ends at the
cutoff, an unlisted record can also qualify by exact distance equality.
For FP32 vectors the evaluator recomputes that cutoff using the reranker's
L2 kernel so both values use the same arithmetic. With ID-only ground truth,
it reads base vectors to recover the cutoff and the number of tied slots.
These reads happen before the timed search.
