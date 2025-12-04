# rag_catalog.py

import numpy as np #for cosine similarity
import pandas as pd #for table of metadata df_eta
from openai import OpenAI #for embeddings model (text-embedding-3-large) and chat model (gpt-4o-mini)

client = OpenAI() #create client that will use OPENAI_API_KEY

# 1️⃣ Carico TUTTO una sola volta (veloce)
#    Questa è la tabella che hai costruito nel notebook Databricks.
df_meta = pd.read_csv("column_embeddings_export.csv")  
# 👆 SALVATA dalla tabella Databricks, come da istruzioni precedenti.
#this is the csv extracted from databricks after done the embeddings
#this contain table_schema, table_name, column_name, column_description, embedding
#we use this solution because warehouse in free edition is very very slow and it gets always the timeout error
#this solution is with zero timeout and works in local memory


# ----------- Embedding funzione -----------
#this transform the text in a vector 
#we need this to transform the query of the user and the column_description to use them for the similarity search
def embed(text):
    text = text or ""
    return client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    ).data[0].embedding

# ----------- Cosine Similarity -----------
#a cosine near 1, text are semanticaly similar; 0 not similar; negative opposite (we dont need this one)
def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# ----------- Ricerca locale -----------
#here we are doing the semantic search
def search_column_embeddings(query, top_k=5):

    q_emb = embed(query) #this transform the user query in a vector q_emb

    df_meta["local_emb"] = df_meta["column_description"].apply(embed) #for each row of df_meta it takes the column_description, call embed and save the vector in the new column local_emb
    df_meta["similarity"] = df_meta["local_emb"].apply(lambda e: cosine_sim(e, q_emb)) #for each row, takes local_emb (embedding of the description), evaluate the cosine similarity with q_emb (embedding of the query), saves the result in "similarity"

    return df_meta.sort_values("similarity", ascending=False).head(top_k) #sort all the column in descent order for similarity; takes the first 5, gives pd dataframe with the most relevant rows
#this dataframe has to be used in ask_catalog

# ----------- RAG finale -----------
#asks to search_column_embedding to find the most relevant columns for "question"
def ask_catalog(question: str):

    rows = search_column_embeddings(question) #rows is the dataframe of top_k results

    context = "\n".join(
        f"- {r.table_schema}.{r.table_name}.{r.column_name}: {r.column_description}"
        for _, r in rows.iterrows()
    )

    prompt = f"""
You are a data catalog assistant. Answer **in English** only.

Question: {question}

Relevant columns found:
{context}

Provide:
• Why these columns are relevant  
• A short explanation  
• Optional: an SQL query that uses these columns  
"""


    reply = client.chat.completions.create( #call to gpt-4o-mini
        model="gpt-4o-mini", 
        messages=[{"role":"user","content":prompt}]
    )

    return reply.choices[0].message.content #takes the text generated from the model (the first choice)
#ask_catalog return a string with the explanation and eventual sql query