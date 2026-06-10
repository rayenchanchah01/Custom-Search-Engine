import pickle
import math
from .utils import tokenize

class Searcher:
    def __init__(self, index_file='index.pkl'):
        self.index_file = index_file
        self.inverted_index = {}
        self.doc_lengths = {}
        self.doc_mapping = {}
        self.total_docs = 0
        self.load_index()

    def load_index(self):
        try:
            with open(self.index_file, 'rb') as f:
                data = pickle.load(f)
                self.inverted_index = data['inverted_index']
                self.doc_lengths = data['doc_lengths']
                self.doc_mapping = data['doc_mapping']
                self.total_docs = len(self.doc_mapping)
        except FileNotFoundError:
            print(f"Index file {self.index_file} not found. Please build the index first.")

    def search(self, query, top_k=5):
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = {}
        
        for token in query_tokens:
            if token in self.inverted_index:
                # Document frequency (how many docs contain this token)
                df = len(self.inverted_index[token])
                # Inverse Document Frequency
                idf = math.log10(self.total_docs / df)
                
                # Calculate TF-IDF for each matching document
                for doc_id, tf in self.inverted_index[token].items():
                    # Term Frequency normalization (TF / doc_length)
                    normalized_tf = tf / self.doc_lengths[doc_id]
                    tfidf_score = normalized_tf * idf
                    
                    scores[doc_id] = scores.get(doc_id, 0) + tfidf_score

        # Sort documents by score in descending order
        ranked_results = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        
        # Format results
        results = []
        for doc_id, score in ranked_results[:top_k]:
            results.append({
                'document': self.doc_mapping[doc_id],
                'score': round(score, 4)
            })
            
        return results
