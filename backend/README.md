# Ruvisa backend

FastAPI serves the website. MongoDB stores users, scans, the shop, and feedback.
The face models, scrapers, and chat agent stay in the repo root (`agent/`, `labeling/`, `scrapper/`). This folder is only the web app and the database.

You do **not** design the schema by hand in MongoDB Compass. The schema is written down in [`app/db/schema.py`](app/db/schema.py). MongoDB creates a collection the first time the code inserts a document. Your job is to install MongoDB and give the app the connection string.

## How a request moves

```
frontend (React)
    ->  backend/app/main.py          starts FastAPI, mounts /api
    ->  backend/app/api/routes.py    checks the HTTP request, calls a function
    ->  db/crud.py                   old import path, forwards to the repositories
    ->  backend/app/db/repositories  one file per group of data
    ->  MongoDB  database "ruvisa"
```

Example: `POST /api/register` is the `register` function in `routes.py`. It calls `crud.register_user(...)`, which is really `repositories/users.py`. That function inserts one document into the `users` collection.

## What you set up

1. Install [MongoDB Community](https://www.mongodb.com/try/download/community) and start it, or create a free Atlas M0 cluster (no credit card for the free tier).
2. Copy `.env.example` to `.env` if you do not already have one. Local MongoDB needs nothing else:

```
MONGODB_URI=mongodb://localhost:27017
MONGODB_DB=ruvisa
```

3. From the repo root, load the existing catalog (and the old SQLite file, if you have `data/skincare.db`):

```
python scripts/migrate_sqlite_to_mongo.py
```

4. Start the API:

```
uvicorn backend.app.main:app --host 0.0.0.0 --port 8001
```

`uvicorn api.main:app` still works. `api/main.py` just forwards to this package.

Open `http://127.0.0.1:8001/health`. `database` should be `ok`. If MongoDB is not running, it says `degraded`.

## Files

### `app/main.py`

Creates the FastAPI app, allows the frontend to call it (CORS), serves uploaded face photos from `/api/uploads`, and checks MongoDB when the process starts.

### `app/config.py`

Reads `MONGODB_URI` and `MONGODB_DB` from `.env`. Also the path to the `uploads/` folder. Face photos are files on disk. The database stores the path, not the image. The free MongoDB tier is 512 MB, which is too small for photos.

### `app/schemas.py`

The JSON shape of requests and responses (Pydantic). This is the API contract, not the database. Example: `RegisterRequest` is what the browser sends; the `users` collection is what gets stored.

### `app/api/routes.py`

Every HTTP path: register, login, chat, analyze, products, bag, likes, journey, feedback. Handlers should stay thin: validate input, call a repository, return JSON. The long computer-vision scan still lives in this file for now (`/analyze` calls `test_all.run_inference`).

### `app/db/schema.py`

**This is the schema.** Collection names, the fields each document has, and the indexes (unique email, unique bag item per user, product rating for the shop sort). Read this file when you want to know what is stored.

### `app/db/client.py`

One shared MongoDB connection. `next_id()` makes the integer ids the API already returns (`analysis_id`, and so on). MongoDB's own `_id` stays internal. `public()` strips `_id` and `password_hash` before a document is sent to the browser.

### `app/db/repositories/`

The functions that read and write. Same names as the old `db/crud.py`, so the agent did not have to change.

| File | Collections | What it is for |
| --- | --- | --- |
| `users.py` | `users` | Register, login, profile, password. Hashing happens here. |
| `analyses.py` | `analyses` | Save a face scan and compare the last two scans. |
| `catalog.py` | `products`, `product_review_scores` | The shop catalog. `data` is the full product object the recommender expects. |
| `commerce.py` | `bag`, `liked`, `purchases`, `recommendations`, `product_outcomes` | Bag, likes, purchases, and whether a product helped between two scans. |
| `feedback.py` | `user_feedback` | The 1–5 questionnaire. |

`repositories/__init__.py` re-exports those functions. `db/crud.py` in the repo root imports them, so `import db.crud` in `agent/tools.py` still works.

## Collections (the schema, in short)

A collection is like a table. A document is like a row, except lists and nested objects are stored as themselves. SQLite used to keep those as JSON text.

- `users` — account. `user_id` is the id the app uses. `concerns` is a list of strings.
- `analyses` — one face scan. `concern_vector` is 7 numbers. `acne_summary` and `full_report` are objects. `image_path` points at a file in `uploads/`.
- `recommendations` — products suggested for a scan (`analysis_id`).
- `purchases` — what the user bought.
- `bag` and `liked` — one document per user + product. An index forbids duplicates.
- `product_outcomes` — `improved` / `worsened` / `mixed` / `no_change` between two scans.
- `products` — `_id` is the product URL. `category_name` and `rating` are copied out so the shop can filter and sort without opening every product. `data` is the full product.
- `product_review_scores` — `_id` is the product URL. `data` holds concern and skin-type scores from the review analyzer.
- `user_feedback` — five scores from 1 to 5 plus an optional comment.
- `counters` — internal. Holds the next integer id for scans, purchases, and feedback.

## What was left alone on purpose

- `agent/` still decides which tool to call. It imports `db.crud`.
- `labeling/` and `scrapper/` still build the catalog files. The migrate script loads those files into MongoDB.
- `frontend/` still calls the same `/api/...` paths.
- `db/models.py` is an old Pydantic sketch. The live schema is `app/db/schema.py`.
- `tests/` still open `data/skincare.db` directly. They will fail until they are pointed at MongoDB. That is a later pass.

## Words that are easy to mix up

- **Schema** (`app/db/schema.py`): what is stored.
- **Pydantic schema** (`app/schemas.py`): what the HTTP request and response look like.
- **Repository**: the functions that query one group of collections. Routes should not contain MongoDB queries.
- **Index**: a lookup MongoDB maintains, like a unique email, so it does not scan every user on login.
