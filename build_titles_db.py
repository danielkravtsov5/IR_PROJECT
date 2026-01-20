import os
import pickle
import sqlite3
from google.cloud import storage

BUCKET = os.environ["IR_BUCKET_NAME"]          # 315486589
PREFIX = os.environ.get("IR_TITLES_PREFIX", "aux/titles_shards/")
OUT_DB = os.environ.get("IR_TITLES_DB", "/home/kravtdan/titles.db")

def main():
    client = storage.Client()
    blobs = list(client.list_blobs(BUCKET, prefix=PREFIX))
    pkl_blobs = [b for b in blobs if b.name.endswith(".pkl")]
    pkl_blobs.sort(key=lambda b: b.name)

    print("Found shards:", len(pkl_blobs))
    if not pkl_blobs:
        raise RuntimeError("No title shards found. Check IR_TITLES_PREFIX.")

    # SQLite setup
    conn = sqlite3.connect(OUT_DB)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("CREATE TABLE IF NOT EXISTS titles (doc_id INTEGER PRIMARY KEY, title TEXT);")
    conn.commit()

    total = 0
    batch = []
    BATCH_SIZE = 50000

    for i, blob in enumerate(pkl_blobs, 1):
        data = pickle.loads(blob.download_as_bytes())  # dict doc_id->title
        for doc_id, title in data.items():
            batch.append((int(doc_id), str(title)))
        total += len(data)

        if len(batch) >= BATCH_SIZE:
            cur.executemany("INSERT OR REPLACE INTO titles(doc_id, title) VALUES (?, ?);", batch)
            conn.commit()
            batch.clear()
            print(f"[{i}/{len(pkl_blobs)}] inserted so far: {total}")

    if batch:
        cur.executemany("INSERT OR REPLACE INTO titles(doc_id, title) VALUES (?, ?);", batch)
        conn.commit()
        batch.clear()

    # Index already implied by PRIMARY KEY, but ok to be explicit:
    cur.execute("CREATE INDEX IF NOT EXISTS idx_titles_doc_id ON titles(doc_id);")
    conn.commit()

    # sanity
    cur.execute("SELECT COUNT(*) FROM titles;")
    print("DB rows:", cur.fetchone()[0])
    conn.close()
    print("Saved:", OUT_DB)

if __name__ == "__main__":
    main()
