import sqlite3
from vector_store import VectorStore

DB_PATH = "sample.db"

def create_sample_db(path=DB_PATH):
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS customers (
        id INTEGER PRIMARY KEY,
        name TEXT,
        email TEXT,
        country TEXT
    )''')

    cur.execute('''
    CREATE TABLE IF NOT EXISTS orders (
        id INTEGER PRIMARY KEY,
        customer_id INTEGER,
        amount REAL,
        created_at TEXT,
        FOREIGN KEY(customer_id) REFERENCES customers(id)
    )''')

    # insert sample data if empty
    cur.execute('SELECT COUNT(*) FROM customers')
    if cur.fetchone()[0] == 0:
        cur.executemany('INSERT INTO customers (name,email,country) VALUES (?,?,?)', [
            ("Alice","alice@example.com","US"),
            ("Bob","bob@example.com","UK"),
            ("Carol","carol@example.com","US")
        ])
        cur.executemany('INSERT INTO orders (customer_id,amount,created_at) VALUES (?,?,?)', [
            (1,1200.0,'2024-10-01'),
            (1,75.5,'2025-01-03'),
            (2,300.0,'2025-02-10')
        ])
    conn.commit()
    conn.close()

def extract_schema_snippets(path=DB_PATH):
    conn = sqlite3.connect(path)
    cur = conn.cursor()
    snippets = []
    cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table'")
    for name, sql in cur.fetchall():
        cur.execute(f"PRAGMA table_info('{name}')")
        cols = cur.fetchall()
        col_lines = [f"{c[1]} {c[2]}" for c in cols]
        snippet = f"Table: {name}\nColumns:\n" + "\n".join(col_lines)
        snippets.append((name, snippet))
    conn.close()
    return snippets

if __name__ == '__main__':
    print("Creating sample DB...")
    create_sample_db()
    print("Extracting schema snippets and building vector store...")
    snippets = extract_schema_snippets()
    texts = [s for _, s in snippets]
    vs = VectorStore()
    vs.build_from_texts(texts)
    vs.save('schema_faiss.pkl')
    print("Done. Run the API with: uvicorn app:app --reload --port 8000")
