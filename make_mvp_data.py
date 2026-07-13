from __future__ import annotations

from pathlib import Path
import pandas as pd


# =========================================================
# 설정
# =========================================================

SOURCE_DIR = Path(r"C:\Users\bdyang\Desktop\next-spot\data\seoul")
OUTPUT_DIR = Path(r"C:\Users\bdyang\Desktop\Next-Spot 코드\next-spot github\data\public")

FILES = {
    "foot_traffic.csv": "seoul_길단위인구_상권_VwsmTrdarFlpopQq_20260605_132403.csv",
    "stores.csv": "seoul_점포_상권_VwsmTrdarStorQq_20260530_025734.csv",
    "sales.csv": "seoul_추정매출_상권_VwsmTrdarSelngQq_20260605_133415.csv",
}

PRIMARY_KEYWORD = "성수"
FALLBACK_KEYWORD = "성동구"
CHUNK_SIZE = 50_000

TEXT_COLUMN_HINTS = [
    "상권", "자치구", "시군구", "행정동", "법정동",
    "도로", "주소", "지역", "명", "trdar", "dong", "gu"
]


def detect_encoding(file_path: Path) -> str:
    """CSV 인코딩을 순서대로 검사한다."""
    for encoding in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            pd.read_csv(file_path, encoding=encoding, nrows=5, low_memory=False)
            return encoding
        except UnicodeDecodeError:
            continue
        except Exception:
            continue
    return "utf-8"


def find_text_columns(columns: list[str]) -> list[str]:
    """지역 검색에 사용할 가능성이 높은 컬럼을 고른다."""
    matched = [
        col for col in columns
        if any(hint.lower() in str(col).lower() for hint in TEXT_COLUMN_HINTS)
    ]
    return matched or columns


def filter_chunk(chunk: pd.DataFrame, keyword: str) -> pd.DataFrame:
    """한 청크에서 지역 키워드가 들어간 행만 남긴다."""
    text_columns = find_text_columns([str(c) for c in chunk.columns])
    mask = pd.Series(False, index=chunk.index)

    for col in text_columns:
        values = chunk[col].astype(str)
        mask = mask | values.str.contains(keyword, na=False, regex=False)

    return chunk.loc[mask].copy()


def create_filtered_csv(source_path: Path, output_path: Path) -> None:
    if not source_path.exists():
        raise FileNotFoundError(f"원본 파일을 찾지 못했습니다: {source_path}")

    encoding = detect_encoding(source_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        output_path.unlink()

    total_rows = 0
    matched_rows = 0
    wrote_header = False

    print(f"\n처리 시작: {source_path.name}")
    print(f"인코딩: {encoding}")

    for chunk in pd.read_csv(
        source_path,
        encoding=encoding,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        total_rows += len(chunk)
        filtered = filter_chunk(chunk, PRIMARY_KEYWORD)

        if not filtered.empty:
            filtered.to_csv(
                output_path,
                mode="a",
                index=False,
                header=not wrote_header,
                encoding="utf-8-sig",
            )
            wrote_header = True
            matched_rows += len(filtered)

    # 성수 데이터가 전혀 없으면 성동구로 한 번 더 시도한다.
    if matched_rows == 0:
        print(f"'{PRIMARY_KEYWORD}' 결과가 없어 '{FALLBACK_KEYWORD}'로 재검색합니다.")
        total_rows = 0

        for chunk in pd.read_csv(
            source_path,
            encoding=encoding,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            total_rows += len(chunk)
            filtered = filter_chunk(chunk, FALLBACK_KEYWORD)

            if not filtered.empty:
                filtered.to_csv(
                    output_path,
                    mode="a",
                    index=False,
                    header=not wrote_header,
                    encoding="utf-8-sig",
                )
                wrote_header = True
                matched_rows += len(filtered)

    if matched_rows == 0:
        print("지역 매칭 행이 없어 출력 파일을 만들지 않았습니다.")
        return

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"전체 행: {total_rows:,}")
    print(f"저장 행: {matched_rows:,}")
    print(f"출력 파일: {output_path}")
    print(f"출력 크기: {size_mb:.2f} MB")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for output_name, source_name in FILES.items():
        create_filtered_csv(
            source_path=SOURCE_DIR / source_name,
            output_path=OUTPUT_DIR / output_name,
        )

    print("\n완료했습니다. data/public 폴더의 파일 크기를 확인하세요.")


if __name__ == "__main__":
    main()
