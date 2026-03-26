from __future__ import annotations

from app.config import settings
from app.retrieval import RetrievalStore


def main() -> None:
    store = RetrievalStore(settings.index_path)
    count = store.build_from_docs(settings.docs_dir)
    print(f"Indexed {count} chunks from {settings.docs_dir}")


if __name__ == "__main__":
    main()

