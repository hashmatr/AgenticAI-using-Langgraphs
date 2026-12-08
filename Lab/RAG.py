import io, re
import numpy as np, chromadb
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline

# ---- loaded ONCE at startup, never inside an endpoint ----
emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
llm = pipeline('text-generation', model='Qwen/Qwen2.5-0.5B-Instruct', device_map='auto', torch_dtype='auto')
col = chromadb.PersistentClient(path='./chroma_db').get_or_create_collection('chunks', metadata={'hnsw:space': 'cosine'})

def encode(texts):
    return emb.encode(texts, normalize_embeddings=True).tolist()

def extract_pages(filename, data):
    if filename.lower().endswith('.pdf'):
        return [(i + 1, p.extract_text() or '') for i, p in enumerate(PdfReader(io.BytesIO(data)).pages)]
    return [(1, data.decode('utf-8', errors='ignore'))]


import re

def chunk(text, max_words=120, overlap=20):
    sections = re.split(r'(?m)(?=^#{1,3}\s)', text)

    chunks = []

    for section in sections:
        section = section.strip()

        if not section:
            continue

        words = section.split()

        if len(words) <= max_words:
            chunks.append(section)
            continue

        step = max_words - overlap

        for i in range(0, len(words), step):
            piece = words[i:i + max_words]

            if piece:
                chunks.append(' '.join(piece))

    return chunks


def ingest(doc_id, filename, data, version, access):
    ids, texts, metas = [], [], []
    for page, raw in extract_pages(filename, data):
        for j, c in enumerate(chunk(' '.join(raw.split()))):     # TODO: real cleaning, tables
            ids.append(doc_id + '_v' + version + '_p' + str(page) + '_c' + str(j))
            texts.append(c)
            metas.append({'doc_id': doc_id, 'source': filename, 'page': page, 'version': version,
                          'access': access, 'is_current': True})   # TODO: retire older versions
    have = set(col.get(ids=ids)['ids']) if ids else set()
    new = [i for i, x in enumerate(ids) if x not in have]
    if new:
        col.add(ids=[ids[i] for i in new], documents=[texts[i] for i in new],
                metadatas=[metas[i] for i in new], embeddings=encode([texts[i] for i in new]))
    return len(new)

def allowed(groups):
    # access and version filters run INSIDE the search, not in the prompt
    return {'$and': [{'access': {'$in': groups}}, {'is_current': True}]}

def retrieve(q, groups, hybrid=True, top_k=20, top_n=3):
    n = col.count()
    if n == 0:
        return []
    r = col.query(query_embeddings=encode([q]), n_results=min(top_k, n), where=allowed(groups))
    cands = {i: dict(id=i, text=t, meta=m) for i, t, m in zip(r['ids'][0], r['documents'][0], r['metadatas'][0])}
    ranks = [list(cands)]
    if hybrid:                                   # TODO: BM25 is rebuilt on every call, cache it
        g = col.get(where=allowed(groups))
        if g['ids']:
            tok = lambda t: re.findall(r'\w+', t.lower())
            s = BM25Okapi([tok(t) for t in g['documents']]).get_scores(tok(q))
            top = np.argsort(-s)[:top_k]
            ranks.append([g['ids'][i] for i in top])
            for i in top:
                cands.setdefault(g['ids'][i], dict(id=g['ids'][i], text=g['documents'][i], meta=g['metadatas'][i]))
    fused = {}
    for lst in ranks:                            # reciprocal rank fusion
        for pos, i in enumerate(lst):
            fused[i] = fused.get(i, 0) + 1 / (60 + pos + 1)
    pool = [cands[i] for i in sorted(fused, key=fused.get, reverse=True)[:top_k]]
    if not pool:
        return []
    scores = reranker.predict([(q, c['text']) for c in pool])
    best = sorted(zip(pool, scores), key=lambda x: -x[1])[:top_n]
    return [dict(c, score=float(s)) for c, s in best]

SYSTEM = '''Answer using only the supplied context. Cite sources as [n].
If the context is insufficient, reply exactly: INSUFFICIENT_EVIDENCE
If sources disagree, prefer the latest version and explain the conflict.'''

def answer(q, chunks):                           # TODO: dedupe, order, token budget, citation check
    ctx = '\n\n'.join('[' + str(n) + '] (' + c['meta']['source'] + ', page ' + str(c['meta']['page'])
                      + ', version ' + c['meta']['version'] + ')\n' + c['text'] for n, c in enumerate(chunks, 1))
    msgs = [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': 'Context:\n' + ctx + '\n\nQuestion: ' + q}]
    return llm(msgs, max_new_tokens=200, do_sample=False)[0]['generated_text'][-1]['content'].strip()
