import os
import pickle
import numpy as np

EMBED_MODEL = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    _HAS_SENTE = True
except Exception:
    _HAS_SENTE = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class VectorStore:
    def __init__(self, model_name=None):
        self.model_name = model_name or EMBED_MODEL
        self.texts = []
        self.index = None
        self.use_fallback = False
        if _HAS_SENTE:
            try:
                self.model = SentenceTransformer(self.model_name)
            except Exception:
                # if downloading/initializing the HF model fails, fall back to TF-IDF
                self.model = None
                self.tfidf = TfidfVectorizer()
                self.use_fallback = True
        else:
            # offline fallback: TF-IDF
            self.model = None
            self.tfidf = TfidfVectorizer()
            self.use_fallback = True

    def build_from_texts(self, texts):
        self.texts = texts
        if not self.use_fallback:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            dim = embeddings.shape[1]
            index = faiss.IndexFlatL2(dim)
            index.add(embeddings)
            self.index = index
        else:
            self.tfidf_matrix = self.tfidf.fit_transform(texts)

    def query(self, text, k=3):
        if not self.use_fallback:
            emb = self.model.encode([text], convert_to_numpy=True)
            D, I = self.index.search(emb, k)
            results = []
            for idx in I[0]:
                results.append(self.texts[int(idx)])
            return results
        else:
            qv = self.tfidf.transform([text])
            sims = cosine_similarity(qv, self.tfidf_matrix)[0]
            idxs = np.argsort(-sims)[:k]
            return [self.texts[int(i)] for i in idxs]

    def save(self, path):
        data = {
            'texts': self.texts,
            'model_name': self.model_name,
            'use_fallback': self.use_fallback
        }
        with open(path + '.meta', 'wb') as f:
            pickle.dump(data, f)
        if not self.use_fallback:
            faiss.write_index(self.index, path + '.index')
        else:
            with open(path + '.tfidf', 'wb') as f:
                pickle.dump(self.tfidf, f)

    def load(self, path):
        with open(path + '.meta', 'rb') as f:
            data = pickle.load(f)
        self.texts = data['texts']
        self.model_name = data.get('model_name', self.model_name)
        self.use_fallback = data.get('use_fallback', False)
        if not self.use_fallback:
            try:
                from sentence_transformers import SentenceTransformer
                import faiss
                self.model = SentenceTransformer(self.model_name)
                self.index = faiss.read_index(path + '.index')
            except Exception:
                # fallback to TF-IDF if loading the HF model fails
                with open(path + '.tfidf', 'rb') as f:
                    self.tfidf = pickle.load(f)
                self.use_fallback = True
        else:
            with open(path + '.tfidf', 'rb') as f:
                self.tfidf = pickle.load(f)
            # build TF-IDF matrix for the stored texts
            self.tfidf_matrix = self.tfidf.transform(self.texts)
