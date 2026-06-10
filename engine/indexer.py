import os
import pickle
from collections import defaultdict, Counter
from .utils import tokenize

class Indexer:
    def __init__(self, data_dir='data', index_file='index.pkl'):
        self.data_dir = data_dir
        self.index_file = index_file
        # inverted_index maps: word -> {doc_id: term_frequency}
        self.inverted_index = defaultdict(dict)
        # document stats: doc_id -> total words (for TF normalization)
        self.doc_lengths = {}
        # Mapping doc_id to actual file paths
        self.doc_mapping = {}

    def build_index(self):
        print("Building index...")
        doc_id = 0
        
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
        for filename in os.listdir(self.data_dir):
            filepath = os.path.join(self.data_dir, filename)
            if os.path.isfile(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read()
                    
                tokens = tokenize(text)
                self.doc_lengths[doc_id] = len(tokens)
                self.doc_mapping[doc_id] = filename
                
                # Count term frequencies in this document
                term_counts = Counter(tokens)
                for term, count in term_counts.items():
                    self.inverted_index[term][doc_id] = count
                    
                doc_id += 1
                
        self.save_index()
        print(f"Index built successfully for {doc_id} documents.")

    def save_index(self):
        data = {
            'inverted_index': dict(self.inverted_index),
            'doc_lengths': self.doc_lengths,
            'doc_mapping': self.doc_mapping
        }
        with open(self.index_file, 'wb') as f:
            pickle.dump(data, f)
