import os
import io
import pickle
import tempfile
import itertools
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import closing

from google.cloud import storage

# =========================
# GCP CONFIG
# =========================
PROJECT_ID = "data-assignment-3-480311"

def get_bucket(bucket_name):
    return storage.Client(project=PROJECT_ID).bucket(bucket_name)

# =========================
# FILE OPEN HELPER (LOCAL + GCS)
# =========================
def _open(path, mode, bucket=None):
    # Local filesystem
    if bucket is None:
        return open(path, mode)

    blob = bucket.blob(path)

    # Newer google-cloud-storage versions
    if hasattr(blob, "open"):
        return blob.open(mode)

    # ---------- Fallback for Dataproc ----------
    # READ
    if "r" in mode:
        data = blob.download_as_bytes()
        f = io.BytesIO(data)
        f.name = Path(path).name
        return f

    # WRITE: temp file → upload on close
    class _TempUploadFile:
        def __init__(self, blob):
            self._blob = blob
            self._tmp = tempfile.NamedTemporaryFile(mode="wb", delete=False)
            self.name = Path(path).name

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.close()
            return False

        def write(self, b): return self._tmp.write(b)
        def tell(self): return self._tmp.tell()
        def flush(self): return self._tmp.flush()

        def close(self):
            try:
                self._tmp.flush()
                self._tmp.close()
                self._blob.upload_from_filename(self._tmp.name)
            finally:
                try:
                    os.remove(self._tmp.name)
                except Exception:
                    pass

    return _TempUploadFile(blob)

# =========================
# CONSTANTS
# =========================
BLOCK_SIZE = 1_999_998
TUPLE_SIZE = 6
TF_MASK = 2**16 - 1

# =========================
# MULTI FILE WRITER
# =========================
class MultiFileWriter:
    def __init__(self, base_dir, name, bucket_name=None):
        self._base_dir = Path(base_dir)
        self._bucket = None if bucket_name is None else get_bucket(bucket_name)

        self._file_gen = (
            _open(str(self._base_dir / f"{name}_{i:03}.bin"), "wb", self._bucket)
            for i in itertools.count()
        )
        self._f = next(self._file_gen)

    def write(self, b):
        locs = []
        while b:
            pos = self._f.tell()
            remaining = BLOCK_SIZE - pos

            if remaining == 0:
                self._f.close()
                self._f = next(self._file_gen)
                pos = 0
                remaining = BLOCK_SIZE

            self._f.write(b[:remaining])
            name = self._f.name
            locs.append((name, pos))
            b = b[remaining:]

        return locs

    def close(self):
        self._f.close()

# =========================
# MULTI FILE READER
# =========================
class MultiFileReader:
    def __init__(self, base_dir, bucket_name=None):
        self._base_dir = Path(base_dir)
        self._bucket = None if bucket_name is None else get_bucket(bucket_name)
        self._open_files = {}

    def read(self, locs, n_bytes):
        out = []
        for fname, offset in locs:
            path = str(self._base_dir / fname)
            if path not in self._open_files:
                self._open_files[path] = _open(path, "rb", self._bucket)
            f = self._open_files[path]
            f.seek(offset)

            chunk = f.read(min(n_bytes, BLOCK_SIZE - offset))
            out.append(chunk)
            n_bytes -= len(chunk)
            if n_bytes <= 0:
                break

        return b"".join(out)


    def close(self):
        for f in self._open_files.values():
            f.close()

# =========================
# INVERTED INDEX
# =========================
class InvertedIndex:
    def __init__(self, docs=None):
        self.df = Counter()
        self.term_total = Counter()
        self._posting_list = defaultdict(list)
        self.posting_locs = defaultdict(list)

        if docs:
            for doc_id, tokens in docs.items():
                self.add_doc(doc_id, tokens)

    def add_doc(self, doc_id, tokens):
        counts = Counter(tokens)
        self.term_total.update(counts)
        for w, tf in counts.items():
            self.df[w] += 1
            self._posting_list[w].append((doc_id, tf))

    def write_index(self, base_dir, name, bucket_name=None):
        path = str(Path(base_dir) / f"{name}.pkl")
        bucket = None if bucket_name is None else get_bucket(bucket_name)
        with _open(path, "wb", bucket) as f:
            pickle.dump(self, f)

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["_posting_list"]
        return state

    @staticmethod
    def write_a_posting_list(b_w_pl, base_dir, bucket_name=None):
        bucket_id, word_pls = b_w_pl
        posting_locs = defaultdict(list)

        with closing(MultiFileWriter(base_dir, bucket_id, bucket_name)) as writer:
            for w, pl in word_pls:
                b = b"".join(
                    ((doc << 16 | (tf & TF_MASK)).to_bytes(TUPLE_SIZE, "big"))
                    for doc, tf in pl
                )
                locs = writer.write(b)
                posting_locs[w].extend(locs)

            path = str(Path(base_dir) / f"{bucket_id}_posting_locs.pickle")
            bucket = None if bucket_name is None else get_bucket(bucket_name)
            with _open(path, "wb", bucket) as f:
                pickle.dump(posting_locs, f)

        return bucket_id

    @staticmethod
    def read_index(base_dir, name, bucket_name=None):
        path = str(Path(base_dir) / f"{name}.pkl")
        bucket = None if bucket_name is None else get_bucket(bucket_name)
        with _open(path, "rb", bucket) as f:
            return pickle.load(f)
        
    def read_a_posting_list(self, base_dir, w, bucket_name=None):
        locs = self.posting_locs.get(w, [])
        if not locs:
            return []

        # number of postings = df[w]
        n_postings = self.df.get(w, 0)
        if n_postings == 0:
            return []

        n_bytes = n_postings * TUPLE_SIZE

        reader = MultiFileReader(base_dir, bucket_name)
        try:
            b = reader.read(locs, n_bytes)
        finally:
            reader.close()

        # decode 6-byte tuples: (doc_id << 16) | tf
        pl = []
        for i in range(0, len(b), TUPLE_SIZE):
            x = int.from_bytes(b[i:i+TUPLE_SIZE], "big")
            doc_id = x >> 16
            tf = x & TF_MASK
            pl.append((doc_id, tf))
        return pl

