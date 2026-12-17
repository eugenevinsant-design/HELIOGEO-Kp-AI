import os
import sys

# Читаем ТОЛЬКО эти расширения (нижний регистр)
ALLOWED_EXTS = {".py", ".md"}

SKIP_DIRS = {
    ".git", "node_modules", "venv", ".venv", "__pycache__",
    "dist", "build", ".tox", ".eggs", ".mypy_cache", ".pytest_cache",
    "target", "out", ".idea", ".vscode", ".gradle",
}

SKIP_FILES = {".env", ".env.local", ".env.production", ".env.development"}

MAX_FILE_BYTES = 500_000

def dump_repo(root: str, out_path: str) -> None:
    root = os.path.abspath(root)
    written = 0
    skipped = 0
    with open(out_path, "w", encoding="utf-8", errors="replace") as out:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in sorted(filenames):
                if name in SKIP_FILES:
                    skipped += 1
                    continue
                ext = os.path.splitext(name)[1].lower()
                if ext not in ALLOWED_EXTS:
                    skipped += 1
                    continue
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, root)
                try:
                    with open(full, "rb") as f:
                        data = f.read(MAX_FILE_BYTES + 1)
                except OSError:
                    skipped += 1
                    continue
                if len(data) > MAX_FILE_BYTES:
                    skipped += 1
                    continue
                text = data.decode("utf-8", errors="replace")
                out.write(f"# FILE: {rel}\n")
                out.write(text)
                if not text.endswith("\n"):
                    out.write("\n")
                out.write("# " + "-" * 12 + "\n\n")
                written += 1
    print(f"Готово: {written} файлов в дамп (.py и .md), пропущено {skipped}")
    print(f"Файл: {os.path.abspath(out_path)}")

if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    out = sys.argv[2] if len(sys.argv) > 2 else "repo_dump.txt"
    dump_repo(root, out)
