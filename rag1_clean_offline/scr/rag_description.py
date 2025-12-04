import numpy as np
import pandas as pd
from openai import OpenAI
from db_utils import run_sql

client = OpenAI()

def embed(text):
    text = text or ""
    return client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    ).data[0].embedding

def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def load_embedding(schema, table):
    sql = f"""
        SELECT embedding
        FROM bakehouse.rag_demo.table_docs
        WHERE table_schema = '{schema}'
          AND table_name = '{table}'
    """
    df = run_sql(sql)
    if df.empty:
        return None
    return eval(df["embedding"].iloc[0])

def search_table_descriptions(query, top_k=5):
    df = run_sql("""
        SELECT table_schema, table_name, table_description
        FROM bakehouse.rag_demo.table_docs
    """)

    q_emb = embed(query)
    df["local_emb"] = df["table_description"].apply(embed)
    df["similarity"] = df["local_emb"].apply(lambda e: cosine_sim(e, q_emb))

    top = df.sort_values("similarity", ascending=False).head(top_k)
    top["embedding"] = top.apply(
        lambda r: load_embedding(r.table_schema, r.table_name),
        axis=1
    )
    return top

def ask_description(question: str):
    rows = search_table_descriptions(question)

    context = "\n".join(
        f"- {r.table_schema}.{r.table_name}: {r.table_description}"
        for _, r in rows.iterrows()
    )

    prompt = f"""
You are an assistant for Unity Catalog. Answer **in English** only.

Question: {question}

Relevant tables found:
{context}

Provide:
• Why these tables are relevant  
• A short explanation  
• Optional: an SQL query  
"""


    reply = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}]
    )

    return reply.choices[0].message.content
