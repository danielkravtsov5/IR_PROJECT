# Information Retrieval Final Project (2025–2026)

## Overview
This project implements a full-scale search engine over the English Wikipedia corpus as part of the Information Retrieval course.

The engine supports efficient, high-quality retrieval using multiple ranking signals while meeting strict runtime constraints.

Main features:
- BM25 ranking over document body
- BM25 ranking over document titles
- Anchor text scoring (IDF × TF)
- PageRank-based boosting (optional)
- Title phrase and bigram boosting
- Result merging and normalization inspired by course material
- Fully local execution (no external services at query time)

---

## API
The search engine is exposed via a Flask web server.

### Search Endpoint
GET /search?query=<query_string>

css
Copy code

Returns the top-ranked results for the given query.

Example:
http://<SERVER_IP>:8080/search?query=mount+everest

yaml
Copy code

---

## Project Structure
.
├── backend/
│ ├── preprocessing.py # Tokenization and normalization
│ ├── inverted_index_gcp.py # Inverted index reader (GCS-compatible)
│ └── ranking_utils.py # Ranking and scoring helpers
│
├── search_frontend.py # Flask server and main search logic
├── build_titles_db.py # Builds SQLite DB mapping doc_id → title
├── requirements.txt # Python dependencies
├── README.md # Project documentation

yaml
Copy code

---

## Retrieval Pipeline
At query time, the engine performs the following steps:

1. Tokenize and normalize the query.
2. Retrieve candidates using:
   - BM25 over body index
   - BM25 over title index
   - Anchor text scoring
3. Normalize scores per signal.
4. Merge rankings using weighted linear combination.
5. Apply optional PageRank boosting.
6. Apply title phrase and bigram boosts.
7. Return top-K results.

All ranking and scoring is performed **locally**, without calling external APIs.

---

## Index Data
All index files (posting lists, dictionaries, auxiliary statistics) are stored in a **public Google Cloud Storage bucket**.

The search engine reads index data directly from the bucket at runtime.

Bucket access instructions:
- The bucket is configured for public read access.
- No authentication is required at query time.

---

## Running the Server

### 1. Create a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
2. Install dependencies
bash
Copy code
pip install -r requirements.txt
3. Set required environment variables
bash
Copy code
export IR_BUCKET_NAME=<your_bucket_name>
export IR_BASE_DIR=<body_index_path>
export IR_TITLE_BASE_DIR=<title_index_path>
export IR_ANCHOR_BASE_DIR=<anchor_index_path>
export IR_TITLES_DB=/home/<user>/titles.db
4. Run the server
bash
Copy code
python3 search_frontend.py
Or run in background:

bash
Copy code
nohup python3 search_frontend.py > server.log 2>&1 &
Performance Guarantees
No query uses cached results.

Query latency is below 35 seconds for all test queries.

Average Precision@10 exceeds 0.1 on the provided test set.

The server remains accessible during the official testing window.

Notes
The system uses only locally stored data and statically installed Python packages.

No external services or APIs are called during query processing.

The implementation follows techniques covered in the course lectures and assignments.

Author
Daniel Kravtsov