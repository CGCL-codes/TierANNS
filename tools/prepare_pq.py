"""Train a product quantizer and encode a TierANNS base matrix in ID order."""

import argparse
import configparser
import os
from pathlib import Path
import struct
import tempfile

try:
    import faiss
    import numpy as np
except ImportError as error:
    raise SystemExit(
        f"PQ training requires faiss-cpu and numpy ({error}). "
        "Activate the build environment and run python3 -m pip install -r tools/requirements.txt"
    ) from error

# SPTAG VectorValueType and the matching on-disk scalar type.
TYPES = {"int8": (0, "i1"), "uint8": (1, "u1"), "float32": (3, "<f4")}


def sample_training_rows(base, count, seed):
    """Draw one contiguous sample per stratum to limit random disk reads."""
    rows, dim = base.shape
    count = min(rows, count)
    rng = np.random.default_rng(seed)
    blocks = max(1, min(512, count // 256))
    sample = np.empty((count, dim), dtype=np.float32)
    for block in range(blocks):
        lo, hi = rows * block // blocks, rows * (block + 1) // blocks
        start, stop = count * block // blocks, count * (block + 1) // blocks
        size = stop - start
        offset = rng.integers(lo, hi - size + 1)
        sample[start:stop] = base[offset:offset + size]
    return sample


def prepare(base_path, codes, book, value_type, dimension, width, seed, threads,
            train_rows, batch_rows):
    tag, dtype = TYPES[value_type]
    dtype = np.dtype(dtype)
    with base_path.open("rb") as f:
        n, d = struct.unpack("<ii", f.read(8))
    if d <= 0 or d != dimension or width <= 0 or d % width:
        raise ValueError("Check dimension and pq_bytes in [dataset]")
    if min(n, train_rows) < 256 or min(threads, batch_rows) < 1:
        raise ValueError("Training needs at least 256 rows and positive batch and thread counts")
    if base_path.stat().st_size != 8 + n * d * dtype.itemsize:
        raise ValueError("Base file size differs from the header and value_type")
    if codes.resolve() == book.resolve():
        raise ValueError("Choose separate paths for pq_codes and pq_codebook")
    for output in (codes, book):
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)

    base = np.memmap(base_path, dtype=dtype, mode="r", offset=8, shape=(n, d))
    faiss.omp_set_num_threads(threads)
    pq = faiss.ProductQuantizer(d, width, 8)
    pq.cp.seed = seed
    train = sample_training_rows(base, train_rows, pq.cp.seed)
    pq.cp.max_points_per_centroid = (len(train) + 255) // 256
    print(f"Training {width} subquantizers on {len(train):,} rows", flush=True)
    pq.train(train)
    del train, base
    centers = faiss.vector_to_array(pq.centroids)
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        centers = np.clip(np.rint(centers), limits.min, limits.max)
    centers = centers.astype(dtype)
    # Encode against precisely the same centers that the C++ ADC reader sees.
    faiss.copy_array_to_vector(centers.astype(np.float32), pq.centroids)

    with tempfile.TemporaryDirectory(dir=codes.parent) as cdir, \
            tempfile.TemporaryDirectory(dir=book.parent) as bdir:
        temp_book = Path(bdir) / "codebook"
        temp_codes = Path(cdir) / "codes"
        with temp_book.open("wb") as out:
            out.write(struct.pack("<BBiii", 1, tag, width, 256, d // width))
            centers.tofile(out)
        with base_path.open("rb") as source, temp_codes.open("wb") as out:
            source.seek(8)
            out.write(struct.pack("<ii", n, width))
            for start in range(0, n, batch_rows):
                stop = min(n, start + batch_rows)
                block = np.fromfile(source, dtype=dtype, count=(stop - start) * d)
                vectors = block.reshape(stop - start, d).astype(np.float32, copy=False)
                pq.compute_codes(vectors).tofile(out)
                if stop == n or start // 10_000_000 != stop // 10_000_000:
                    print(f"Encoded {stop:,} / {n:,}", flush=True)
        if temp_codes.stat().st_size != 8 + n * width:
            raise OSError("Incomplete PQ output")
        # Publish without replacing existing files. Roll back the first link
        # if another builder wins the race for the second output.
        os.link(temp_book, book)
        try:
            os.link(temp_codes, codes)
        except OSError:
            if book.samefile(temp_book):
                book.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("config", type=Path, nargs="?")
    inputs.add_argument("--dataset", nargs=7, metavar=(
        "BASE", "CODES", "CODEBOOK", "TYPE", "DIMENSION", "PQ_BYTES", "SEED"))
    parser.add_argument("--train-rows", type=int, default=1_000_000)
    parser.add_argument("--batch-rows", type=int, default=262_144)
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    if args.dataset:
        # The C++ builder has already parsed the INI and resolved all paths.
        base, codes, book, dtype, dim, width, seed = args.dataset
        prepare(Path(base), Path(codes), Path(book), dtype, int(dim), int(width),
                int(seed), args.threads, args.train_rows, args.batch_rows)
    else:
        ini = configparser.ConfigParser(interpolation=None)
        with args.config.open() as source:
            ini.read_file(source)
        data = ini["dataset"]
        paths = [args.config.parent / data[key]
                 for key in ("base_vectors", "pq_codes", "pq_codebook")]
        prepare(*paths, data["value_type"].lower(), data.getint("dimension"),
                data.getint("pq_bytes"), ini.getint("build", "random_seed", fallback=42),
                args.threads, args.train_rows, args.batch_rows)
        print(paths[2], paths[1], sep="\n")


if __name__ == "__main__":
    main()
