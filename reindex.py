# reindex.py
import sys
import os
import django

# Setup Django environment
sys.path.append(os.path.dirname(__file__))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "ragchat.settings")
django.setup()

from chatapp.llm_pipeline import reindex_all

if __name__ == "__main__":
    print("🔄 Starting reindexing of PDFs...")
    result = reindex_all()
    print(result)
    print("✅ Done!")


