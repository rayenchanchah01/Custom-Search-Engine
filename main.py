import sys
import time
from engine.indexer import Indexer
from engine.searcher import Searcher

def print_help():
    print("Custom Search Engine CLI")
    print("Usage:")
    print("  python main.py build   - Reads 'data/' directory and builds the inverted index")
    print("  python main.py search  - Starts the interactive search prompt")

def main():
    if len(sys.argv) < 2:
        print_help()
        return

    command = sys.argv[1].lower()

    if command == 'build':
        start_time = time.time()
        indexer = Indexer()
        indexer.build_index()
        elapsed = time.time() - start_time
        print(f"Time taken to build index: {elapsed:.4f} seconds")
        
    elif command == 'search':
        searcher = Searcher()
        if searcher.total_docs == 0:
            return
            
        print("Ready for queries. Type 'exit' or 'quit' to stop.")
        while True:
            try:
                query = input("\nSearch > ")
                if query.lower() in ['exit', 'quit']:
                    break
                    
                start_time = time.time()
                results = searcher.search(query, top_k=5)
                elapsed = time.time() - start_time
                
                if not results:
                    print("No results found.")
                else:
                    print(f"Found {len(results)} results in {elapsed:.5f} seconds:")
                    for i, r in enumerate(results, 1):
                        print(f"  {i}. {r['document']} (Score: {r['score']})")
            except (KeyboardInterrupt, EOFError):
                break
    else:
        print("Unknown command.")
        print_help()

if __name__ == '__main__':
    main()
