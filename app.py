import os
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from llm import LlamaWrapper
from vector_store import VectorStore
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import sqlite3
import re

load_dotenv()

app = FastAPI()

# Serve static UI
app.mount("/static", StaticFiles(directory="static"), name="static")



class QueryIn(BaseModel):
    question: str


class ExecuteIn(BaseModel):
    sql: str

# Load or build vector store
VS_PATH = 'schema_faiss.pkl'
vs = VectorStore()
# Accept either a FAISS index (.index) or TF-IDF fallback (.tfidf) alongside .meta
if os.path.exists(VS_PATH + '.meta') and (os.path.exists(VS_PATH + '.index') or os.path.exists(VS_PATH + '.tfidf')):
    vs.load(VS_PATH)
else:
    raise RuntimeError('Vector store not found. Run db_setup.py to build it.')

llm = LlamaWrapper()

PROMPT_TEMPLATE = '''You are a SQL generator. Given the database schema snippets and a natural language question, produce a single valid SQL query targeting SQLite. Use only the schema information provided. Output only the SQL query without explanation.

Schema:
{schema}

Question: {question}

SQL:
'''

@app.post('/chat')
def chat(body: QueryIn):
    q = body.question
    try:
        relevant = vs.query(q, k=3)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    schema_text = '\n\n'.join(relevant)
    prompt = PROMPT_TEMPLATE.format(schema=schema_text, question=q)
    try:
        sql = llm.generate(prompt, max_tokens=256, temperature=0.0)
    except Exception as e:
        # Fallback heuristic SQL generation when local Llama not available.
        # Handle common aggregation pattern: customers with total orders > N
        ql = q.lower()
        if 'total orders' in ql and '>' in ql:
            # extract number
            import re
            m = re.search(r'>\s*(\d+)', ql)
            num = m.group(1) if m else '0'
            sql = f"SELECT c.id, c.name, SUM(o.amount) as total FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name HAVING total > {num};"
        else:
            sql = '-- Could not generate SQL: local Llama model unavailable.'
    return {"sql": sql}


@app.get('/')
def read_ui():
    return FileResponse('static/index.html')


@app.post('/execute')
def execute_sql(body: ExecuteIn):
    sql = body.sql or ''
    sql = sql.strip()
    if sql.endswith(';'):
        sql = sql[:-1].strip()

    # Basic validation: only allow SELECT queries (or WITH ... SELECT)
    m = re.match(r'^(?:with\b)?\s*(\w+)', sql, re.IGNORECASE)
    if not m:
        raise HTTPException(status_code=400, detail='Unable to parse SQL statement')
    first = m.group(1).lower()
    if first not in ('select', 'with'):
        raise HTTPException(status_code=400, detail='Only SELECT queries are allowed')

    # Disallow multiple statements or dangerous keywords
    if ';' in sql:
        raise HTTPException(status_code=400, detail='Multiple statements are not allowed')
    forbidden = ['insert', 'update', 'delete', 'drop', 'alter', 'attach', 'pragma', 'vacuum']
    if any(re.search(r'\b' + kw + r'\b', sql, re.IGNORECASE) for kw in forbidden):
        raise HTTPException(status_code=400, detail='Query contains forbidden statements')

    DB_PATH = 'sample.db'
    try:
        conn = sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True)
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(1000)
        # Convert non-serializable types
        def _clean(val):
            if isinstance(val, bytes):
                try:
                    return val.decode('utf-8')
                except Exception:
                    return str(val)
            return val
        rows = [[_clean(c) for c in row] for row in rows]
        return { 'columns': cols, 'rows': rows }
    except sqlite3.DatabaseError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        try:
            cur.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
