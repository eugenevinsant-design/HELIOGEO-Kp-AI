"""Быстрая проверка сборки датасета Kp."""

from swxlib.dataset import build_kp_dataset


def main() -> None:
    df = build_kp_dataset(range(2014, 2026), horizons=(3, 6, 10, 24))
    print(f"rows: {len(df)}")
    print(f"cols: {len(df.columns)}")
    print(f"time: {df.index.min()} .. {df.index.max()}")
    print("\nfeature/target sample columns:")
    print([c for c in df.columns][:12], "...")
    print("\nstorm share (Kp >= 5):")
    for h in (3, 6, 10, 24):
        col = f"kp_t{h}"
        share = (df[col] >= 5).mean() * 100
        print(f"  {col}: {share:5.2f}%")
    print("\nKp distribution (current):")
    print(df["kp"].describe())


if __name__ == "__main__":
    main()
