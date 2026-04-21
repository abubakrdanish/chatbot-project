"""Compatibility wrapper for the unified chat FAISS builder.

Canonical builder remains `chat/build_index.py` (incremental, rich metadata).
"""

from chat.build_index import main


if __name__ == "__main__":
    main()
