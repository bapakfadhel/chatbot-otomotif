import os
from typing import Iterator, Tuple

class FileLoader:
    EXCLUDED_FILES = {
        "curated_rag_kb.txt",
        "curated_rag_kb_extended.txt",
    }

    def __init__(self, directory: str):
        self.directory = directory

    @staticmethod
    def _sort_key(filename: str) -> tuple[int, str]:
        name = filename.lower()
        if name.startswith("curated_"):
            return (0, name)
        if name in {"honda_crv.txt", "wuling_air_ev.txt", "comparison_suv.md", "aki.txt"}:
            return (1, name)
        if name.startswith("dataset_"):
            return (2, name)
        if name.startswith("dummy_"):
            return (3, name)
        return (4, name)

    def load_files(self) -> Iterator[Tuple[str, str]]:
        """
        Yields (filename, content) for supported file types (.txt, .md)
        """
        if not os.path.exists(self.directory):
            raise FileNotFoundError(f"Directory not found: {self.directory}")

        for root, _, files in os.walk(self.directory):
            for file in sorted(files, key=self._sort_key):
                if file.lower().endswith(('.txt', '.md')):
                    if file in self.EXCLUDED_FILES:
                        continue
                    file_path = os.path.join(root, file)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                            yield file, content
                    except Exception as e:
                        print(f"Error reading file {file}: {e}")
