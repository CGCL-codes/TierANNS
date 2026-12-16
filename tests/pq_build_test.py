"""Exercise the installed CLI contract with a small, self-contained dataset."""

import importlib.util
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/tieranns"
ROWS, DIM, WIDTH = 4096, 128, 32


class PqBuildTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="tieranns pq ", dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.ini"
        self.codes = self.root / "pq codes.bin"
        self.book = self.root / "pq.codebook"
        vectors = random.Random(42).getrandbits(ROWS * DIM * 8).to_bytes(ROWS * DIM, "little")
        (self.root / "base.bin").write_bytes(struct.pack("<ii", ROWS, DIM) + vectors)
        (self.root / "queries.bin").write_bytes(struct.pack("<ii", 4, DIM) + vectors[:4 * DIM])
        self.config.write_text(f"""[dataset]
value_type=uint8
dimension={DIM}
pq_bytes={WIDTH}
base_vectors=base.bin
queries=queries.bin
pq_codes={self.codes.name}
pq_codebook={self.book.name}
index_directory=index
[build]
threads=2
head_ratio=0.12
replicas=2
head_candidates=16
neighborhood_size=16
partition_trees=2
refinement_iterations=1
[search]
threads=2
head_candidates=32
rerank_candidates=16
warmup_limit=0
iterations=1
results_file=neighbors.bin
""")

    def invoke(self, command, *, python=False, error=None):
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        if not python:
            env["PATH"] = str(self.root / "no-python")
        result = subprocess.run([BINARY, command, self.config], env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        if error is None:
            self.assertEqual(result.returncode, 0, result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stdout)
        return result.stdout

    def test_partial_and_corrupt_files_are_preserved(self):
        self.codes.write_bytes(struct.pack("<ii", ROWS, WIDTH) + bytes(ROWS * WIDTH))
        self.invoke("build", error="incomplete PQ pair")
        self.assertFalse(self.book.exists())
        self.book.write_bytes(b"invalid")
        self.invoke("build", error="PQ codebook")
        self.assertEqual(self.book.read_bytes(), b"invalid")
        self.codes.unlink()
        self.invoke("build", error="incomplete PQ pair")
        self.assertFalse(self.codes.exists())
        self.assertFalse((self.root / "index/tieranns.ini").exists())

    def test_missing_trainer_and_search_do_not_create_pq_files(self):
        self.invoke("build", error="python3")
        self.invoke("search", error="invalid binary matrix")
        self.assertFalse(self.codes.exists())
        self.assertFalse(self.book.exists())
        self.assertFalse((self.root / "index/HeadIndex").exists())

    def test_new_codes_cannot_overwrite_postings(self):
        self.config.write_text(self.config.read_text().replace(self.codes.name, "index/postings.bin"))
        self.invoke("build", error="PQ output conflicts")
        self.assertFalse((self.root / "index/postings.bin").exists())

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "requires faiss-cpu")
    def test_build_search_then_reuse_without_python(self):
        self.invoke("build-search", python=True)
        self.assertEqual(self.codes.stat().st_size, 8 + ROWS * WIDTH)
        self.assertEqual(self.book.stat().st_size, 14 + DIM * 256)
        self.assertEqual((self.root / "neighbors.bin").read_bytes()[:8], struct.pack("<ii", 4, 10))
        pair = [self.codes.read_bytes(), self.book.read_bytes()]
        self.invoke("build", error="index already exists")
        config = self.config.read_text().replace("index_directory=index", "index_directory=second")
        self.config.write_text(config)
        self.invoke("build")
        self.invoke("search")
        self.assertTrue((self.root / "second/postings.bin").exists())
        self.assertEqual([self.codes.read_bytes(), self.book.read_bytes()], pair)


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
