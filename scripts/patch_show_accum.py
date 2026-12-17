from pathlib import Path
p = Path(r"C:\Users\Евгений\Desktop\DATA\scripts\show_series_data.py")
c = p.read_text(encoding="utf-8")
old_glob = '    for p in sorted(d.glob("*.pkl")):\n'
new_glob = '    for p in sorted(d.glob("*")):\n        if p.suffix not in (".pkl", ".parquet"):\n            continue\n'
old_read = '            df = pd.read_pickle(p)\n'
new_read = '            try:\n                df = pd.read_parquet(p, engine="pyarrow")\n            except Exception:\n                df = pd.read_pickle(p)\n'
a, b = c.count(old_glob), c.count(old_read)
c = c.replace(old_glob, new_glob).replace(old_read, new_read)
p.write_text(c, encoding="utf-8")
print("show patched: glob_occurrences", a, "read_pickle_occurrences", b)
