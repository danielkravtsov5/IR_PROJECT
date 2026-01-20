import os
import math
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from backend.preprocessing import tokenize
from backend.inverted_index_gcp import InvertedIndex
from google.cloud import storage


# ----------------------------
# Helpers
# ----------------------------
def _normalize_scores(score_dict):
    if not score_dict:
        return {}
    mx = max(score_dict.values())
    if mx <= 0:
        return {}
    return {d: s / mx for d, s in score_dict.items()}


def add_feature_boost(ranking, feature_dict, weight=0.0):
    if not ranking or weight == 0 or not feature_dict:
        return ranking
    vals = [feature_dict.get(d, 0.0) for d, _ in ranking]
    mx = max(vals) if vals else 0.0
    if mx <= 0:
        return ranking
    out = [(d, s + weight * (feature_dict.get(d, 0.0) / mx)) for d, s in ranking]
    out.sort(key=lambda x: x[1], reverse=True)
    return out


# ----------------------------
# BM25 from postings
# ----------------------------
class BM25FromIndex:
    def __init__(self, index: InvertedIndex, index_dir: str, bucket_name: str, doc_len=None, avgdl=None):
        self.index = index
        self.index_dir = index_dir
        self.bucket_name = bucket_name

        self.doc_len = doc_len if isinstance(doc_len, dict) else {}
        if avgdl is None:
            avgdl = (sum(self.doc_len.values()) / max(1, len(self.doc_len))) if self.doc_len else 1.0
        self.avgdl = float(avgdl)

        N = getattr(index, "N", None)
        if N is None:
            N = max(1, len(self.doc_len)) if self.doc_len else 1
        self.N = int(N)

    def _idf(self, df: int) -> float:
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, q_tokens, top_n=15000, k1=1.6, b=0.75, max_workers=12, max_terms=None):
        if not q_tokens:
            return []

        uniq_terms = [t for t in set(q_tokens) if t in self.index.df]
        if not uniq_terms:
            return []

        # optional: cap long queries by IDF (keep quality)
        if max_terms is not None and len(uniq_terms) > max_terms:
            tmp = []
            for t in uniq_terms:
                df = self.index.df.get(t, 0)
                if df > 0:
                    tmp.append((t, self._idf(df)))
            tmp.sort(key=lambda x: x[1], reverse=True)
            uniq_terms = [t for t, _ in tmp[:max_terms]]

        def read_term(term):
            df = self.index.df[term]
            idf = self._idf(df)
            plist = self.index.read_a_posting_list(self.index_dir, term, self.bucket_name)
            return idf, plist

        workers = min(max_workers, max(1, len(uniq_terms)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            term_results = list(ex.map(read_term, uniq_terms))

        scores = defaultdict(float)
        for idf, plist in term_results:
            for doc_id, tf in plist:
                doc_id = int(doc_id)
                tf = float(tf)

                dl = float(self.doc_len.get(doc_id, self.avgdl))
                denom = tf + k1 * (1.0 - b + b * (dl / self.avgdl))
                scores[doc_id] += idf * (tf * (k1 + 1.0)) / (denom if denom != 0 else 1.0)

        ranked = list(scores.items())
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_n]


# ----------------------------
# Search Engine
# ----------------------------
class SearchEngine:
    def __init__(self):
        self.TOP_K = 100
        self.MAX_DF = 500_000

        # you're OK spending time for quality:
        self.MAX_POSTINGS_PER_TERM = int(os.environ.get("IR_MAX_POSTINGS_PER_TERM", "250000"))

        self.bucket = os.environ["IR_BUCKET_NAME"]

        self.body_dir = os.environ["IR_BASE_DIR"]
        self.body_name = os.environ.get("IR_BODY_INDEX_NAME", "index")

        self.title_dir = os.environ.get("IR_TITLE_BASE_DIR", "postings_gcp/title")
        self.title_name = os.environ.get("IR_TITLE_INDEX_NAME", "title_index")

        self.anchor_dir = os.environ.get("IR_ANCHOR_BASE_DIR", "postings_gcp/anchor")
        self.anchor_name = os.environ.get("IR_ANCHOR_INDEX_NAME", "anchor_index")

        self.titles_db_path = os.environ.get("IR_TITLES_DB", "/home/kravtdan/titles.db")
        self._titles_conn = None
        self._title_cache = {}

        self.pr = None
        self.pr_prefix = os.environ.get("IR_PAGERANK_PREFIX", "")  # e.g. "postings_gcp/pr/"

        self.N = None
        self.body_index = None
        self.title_index = None
        self.anchor_index = None

        self.bm25_body = None
        self.bm25_title = None

    def _get_titles_conn(self):
        if self._titles_conn is None:
            self._titles_conn = sqlite3.connect(self.titles_db_path, check_same_thread=False)
        return self._titles_conn

    def get_title(self, doc_id: int) -> str:
        if doc_id in self._title_cache:
            return self._title_cache[doc_id]
        conn = self._get_titles_conn()
        cur = conn.cursor()
        cur.execute("SELECT title FROM titles WHERE doc_id = ?;", (int(doc_id),))
        row = cur.fetchone()
        title = row[0] if row else ""
        self._title_cache[doc_id] = title
        return title

    def _load_pagerank_from_bucket(self):
        if not self.pr_prefix:
            return {}

        client = storage.Client()
        pr = {}

        blobs = list(client.list_blobs(self.bucket, prefix=self.pr_prefix))
        part_blobs = [b for b in blobs if "part-" in b.name]
        for b in part_blobs:
            data = b.download_as_text()
            for line in data.splitlines():
                line = line.strip()
                if not line:
                    continue
                if "\t" in line:
                    a, c = line.split("\t", 1)
                elif " " in line:
                    a, c = line.split(" ", 1)
                else:
                    continue
                try:
                    pr[int(a)] = float(c)
                except:
                    pass

        if pr:
            vals = [math.log1p(v) for v in pr.values() if v > 0]
            mx = max(vals) if vals else 1.0
            if mx <= 0:
                mx = 1.0
            for d, v in list(pr.items()):
                pr[d] = math.log1p(v) / mx
        return pr

    def load(self):
        if self.body_index is not None:
            return

        self.body_index = InvertedIndex.read_index(self.body_dir, self.body_name, self.bucket)
        self.title_index = InvertedIndex.read_index(self.title_dir, self.title_name, self.bucket)
        self.anchor_index = InvertedIndex.read_index(self.anchor_dir, self.anchor_name, self.bucket)

        if hasattr(self.body_index, "N"):
            self.N = int(self.body_index.N)
        elif hasattr(self.body_index, "doc_len"):
            self.N = len(self.body_index.doc_len)
        elif hasattr(self.body_index, "DL"):
            self.N = len(self.body_index.DL)
        else:
            conn = self._get_titles_conn()
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM titles;")
            self.N = int(cur.fetchone()[0])

        body_dl = getattr(self.body_index, "DL", None) or getattr(self.body_index, "doc_len", None) or {}
        body_avgdl = (sum(body_dl.values()) / max(1, len(body_dl))) if body_dl else 1.0

        title_dl = getattr(self.title_index, "DL", None) or getattr(self.title_index, "doc_len", None) or {}
        title_avgdl = (sum(title_dl.values()) / max(1, len(title_dl))) if title_dl else 1.0

        self.bm25_body = BM25FromIndex(self.body_index, self.body_dir, self.bucket, doc_len=body_dl, avgdl=body_avgdl)
        self.bm25_title = BM25FromIndex(self.title_index, self.title_dir, self.bucket, doc_len=title_dl, avgdl=title_avgdl)

        if self.pr is None:
            try:
                self.pr = self._load_pagerank_from_bucket()
            except:
                self.pr = {}

    def _anchor_idf_score(self, q_tokens, top_n=15000):
        scores = defaultdict(float)
        q_terms = set(q_tokens)

        for term in q_terms:
            df = self.anchor_index.df.get(term, 0)
            if df <= 0 or df > self.MAX_DF:
                continue
            idf = math.log10(self.N / df)

            plist = self.anchor_index.read_a_posting_list(self.anchor_dir, term, self.bucket)
            if len(plist) > self.MAX_POSTINGS_PER_TERM:
                plist = plist[:self.MAX_POSTINGS_PER_TERM]

            for doc_id, tf in plist:
                scores[int(doc_id)] += idf * float(tf)

        ranked = list(scores.items())
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_n]

    def search(self, query: str):
        self.load()

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        q_tokens_l = [t.lower() for t in q_tokens]
        q_phrase = " ".join(q_tokens_l)

        # MORE DEPTH FOR QUALITY
        body_rank = self.bm25_body.search(q_tokens, top_n=20000, k1=1.6, b=0.75, max_workers=16)
        title_rank = self.bm25_title.search(q_tokens, top_n=20000, k1=2.0, b=0.2, max_workers=16)
        anchor_rank = self._anchor_idf_score(q_tokens, top_n=20000)

        body_n = _normalize_scores(dict(body_rank))
        title_n = _normalize_scores(dict(title_rank))
        anchor_n = _normalize_scores({d: math.log1p(s) for d, s in dict(anchor_rank).items()})

        cand = set(body_n) | set(title_n) | set(anchor_n)
        if not cand:
            return []

        # dynamic weighting
        title_hit_ratio = 0.0
        if title_n:
            present_terms = sum(1 for t in set(q_tokens_l) if self.title_index.df.get(t, 0) > 0)
            title_hit_ratio = present_terms / max(1, len(set(q_tokens_l)))

        if title_hit_ratio >= 0.50:
            W_BODY, W_TITLE, W_ANCHOR = 0.20, 0.70, 0.10
        else:
            W_BODY, W_TITLE, W_ANCHOR = 0.55, 0.30, 0.15

        merged = [(d, W_BODY * body_n.get(d, 0.0) + W_TITLE * title_n.get(d, 0.0) + W_ANCHOR * anchor_n.get(d, 0.0))
                  for d in cand]
        merged.sort(key=lambda x: x[1], reverse=True)

        # phrase bonus on top 12000 docs (more aggressive for quality)
        top_for_phrase = merged[:12000]
        rest = merged[12000:]

        boosted = []
        for d, s in top_for_phrase:
            title = self.get_title(d).lower()

            if q_phrase and q_phrase in title:
                s += 1.50

            for i in range(len(q_tokens_l) - 1):
                bigram = q_tokens_l[i] + " " + q_tokens_l[i + 1]
                if bigram in title:
                    s += 0.45

            boosted.append((d, s))

        merged = boosted + rest
        merged.sort(key=lambda x: x[1], reverse=True)

        # pagerank boost
        merged = add_feature_boost(merged, self.pr or {}, weight=0.12)
        merged.sort(key=lambda x: x[1], reverse=True)

        top = merged[:self.TOP_K]
        return [(doc_id, self.get_title(doc_id)) for doc_id, _ in top]


_ENGINE = None


def get_engine() -> SearchEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = SearchEngine()
    return _ENGINE
