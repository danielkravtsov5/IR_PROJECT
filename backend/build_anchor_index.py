import os
import pickle
from collections import Counter, defaultdict

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, expr
from google.cloud import storage

from preprocessing import tokenize
from inverted_index_gcp import InvertedIndex


def main():
    spark = SparkSession.builder.appName("build_anchor_index").getOrCreate()

    # Ship local python files to executors (Dataproc notebooks need this)
    sc = spark.sparkContext
    sc.addPyFile("/home/dataproc/backend/preprocessing.py")
    sc.addPyFile("/home/dataproc/backend/inverted_index_gcp.py")

    bucket_name = os.environ["IR_BUCKET_NAME"]
    base_dir = os.environ["IR_BASE_DIR"]
    index_name = os.environ.get("IR_ANCHOR_INDEX_NAME", "anchor_index")
    parquet_path = os.environ["WIKI_PARQUET_PATH"]

    # anchor_text: array<struct<id:long, text:string>>
    # We turn it into one big string per doc_id by extracting the .text fields and joining with spaces.
    df = spark.read.parquet(parquet_path).select(
        col("id").alias("doc_id"),
        expr("concat_ws(' ', transform(anchor_text, x -> x.text))").alias("text")
    )

    # ---------- tokenize ----------
    rdd = df.rdd.map(lambda row: (int(row["doc_id"]), tokenize(row["text"] or "")))

    # ---------- build (term, (doc_id, tf)) ----------
    term_doc_tf = rdd.flatMap(
        lambda x: [(t, (x[0], c)) for t, c in Counter(x[1]).items()]
    )

    # ---------- (term, posting_list) ----------
    term_pl = term_doc_tf.groupByKey().mapValues(list)

    # ---------- write posting lists ----------
    bucketed = term_pl.map(lambda x: (x[0][:2], x))
    grouped = bucketed.groupByKey().mapValues(list)

    grouped.map(lambda x: InvertedIndex.write_a_posting_list(x, base_dir, bucket_name)).collect()

    # ---------- build global index ----------
    index = InvertedIndex()
    index.df.update(term_pl.mapValues(len).collectAsMap())
    index.term_total.update(term_pl.mapValues(lambda pl: sum(tf for _, tf in pl)).collectAsMap())

    # ---------- merge posting_locs ----------
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    merged_posting_locs = defaultdict(list)

    for blob in client.list_blobs(bucket, prefix=base_dir):
        if not blob.name.endswith("_posting_locs.pickle"):
            continue
        part = pickle.loads(blob.download_as_bytes())
        for term, locs in part.items():
            merged_posting_locs[term].extend(locs)

    index.posting_locs = merged_posting_locs

    # ---------- write index.pkl ----------
    index.write_index(base_dir, index_name, bucket_name)

    spark.stop()


if __name__ == "__main__":
    main()
