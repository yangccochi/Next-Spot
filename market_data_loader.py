from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DATA_DIR = BASE_DIR / "data" / "public"


def find_market_data_file():
    """
    NEXT-SPOT 상권분석에 사용할 CSV 또는 Excel 파일을 자동으로 찾는다.
    data/public 폴더와 현재 프로젝트 폴더를 함께 탐색한다.
    """
    search_dirs = [
        PUBLIC_DATA_DIR,
        BASE_DIR,
    ]

    candidates = []

    for folder in search_dirs:
        if folder.exists():
            for ext in ["*.csv", "*.xlsx", "*.xls"]:
                candidates.extend(folder.glob(ext))

    if not candidates:
        return None

    priority_keywords = ["상권", "길단위", "인구", "유동", "서울"]

    for file in candidates:
        if any(keyword in file.name for keyword in priority_keywords):
            return file

    return candidates[0]


def read_market_data():
    """
    CSV, XLSX, XLS 파일을 모두 읽는다.
    CSV는 한글 깨짐 방지를 위해 여러 인코딩을 순서대로 시도한다.
    """
    file_path = find_market_data_file()

    if file_path is None:
        return pd.DataFrame(), None

    suffix = file_path.suffix.lower()

    try:
        if suffix == ".csv":
            encodings = ["utf-8-sig", "cp949", "euc-kr", "utf-8"]

            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    return clean_market_data(df), file_path
                except UnicodeDecodeError:
                    continue

            df = pd.read_csv(file_path)
            return clean_market_data(df), file_path

        elif suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(file_path)
            return clean_market_data(df), file_path

        return pd.DataFrame(), file_path

    except Exception as e:
        print(f"상권 데이터 로딩 오류: {e}")
        return pd.DataFrame(), file_path


def clean_market_data(df):
    """
    컬럼명과 문자 데이터를 정리한다.
    """
    if df.empty:
        return df

    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()

    return df


def find_column(df, keywords):
    """
    키워드가 포함된 컬럼명을 자동 탐색한다.
    """
    for col in df.columns:
        col_name = str(col)
        if all(keyword in col_name for keyword in keywords):
            return col

    for col in df.columns:
        col_name = str(col)
        if any(keyword in col_name for keyword in keywords):
            return col

    return None


def get_numeric_columns(df):
    """
    유동인구, 시간대별 인구, 성별 인구, 연령대별 인구처럼
    상권분석에 활용 가능한 수치 컬럼을 찾는다.
    """
    numeric_cols = []

    for col in df.columns:
        col_name = str(col)

        if any(keyword in col_name for keyword in ["유동", "인구", "시간", "연령", "남성", "여성", "총"]):
            converted = pd.to_numeric(df[col], errors="coerce")

            if converted.notna().sum() > 0:
                numeric_cols.append(col)

    return numeric_cols


def filter_market_data(df, location_keyword=None, district_keyword=None):
    """
    사용자가 입력한 지역명 또는 상권명을 기준으로 데이터를 필터링한다.
    """
    if df.empty:
        return df

    filtered = df.copy()

    possible_text_columns = []

    for col in df.columns:
        col_name = str(col)

        if any(keyword in col_name for keyword in ["자치구", "행정동", "상권", "도로", "상권_코드_명", "영역", "동"]):
            possible_text_columns.append(col)

    if not possible_text_columns:
        possible_text_columns = list(df.select_dtypes(include=["object"]).columns)

    if location_keyword:
        location_keyword = str(location_keyword).strip()
        mask = pd.Series(False, index=filtered.index)

        for col in possible_text_columns:
            mask = mask | filtered[col].astype(str).str.contains(location_keyword, na=False)

        filtered = filtered[mask]

    if district_keyword and not filtered.empty:
        district_keyword = str(district_keyword).strip()
        mask = pd.Series(False, index=filtered.index)

        for col in possible_text_columns:
            mask = mask | filtered[col].astype(str).str.contains(district_keyword, na=False)

        filtered = filtered[mask]

    return filtered


def summarize_market_data(df, top_n=5):
    """
    Gemini 분석 프롬프트에 넣을 수 있도록 공공데이터를 요약한다.
    """
    if df.empty:
        return {
            "status": "no_data",
            "summary_text": "입력 조건과 연결되는 상권 데이터가 없습니다.",
            "row_count": 0,
            "columns": [],
        }

    numeric_cols = get_numeric_columns(df)

    summary_lines = []
    summary_lines.append(f"참고 데이터 행 수: {len(df):,}개")
    summary_lines.append(f"사용 가능한 컬럼 수: {len(df.columns):,}개")

    district_col = find_column(df, ["자치구"])
    market_name_col = find_column(df, ["상권", "명"])

    if district_col:
        summary_lines.append("\n자치구별 데이터 분포:")
        top_districts = df[district_col].value_counts().head(top_n)

        for name, count in top_districts.items():
            summary_lines.append(f"- {name}: {count:,}건")

    if market_name_col:
        summary_lines.append("\n주요 상권명 예시:")
        sample_markets = df[market_name_col].dropna().astype(str).unique()[:top_n]

        for market in sample_markets:
            summary_lines.append(f"- {market}")

    if numeric_cols:
        summary_lines.append("\n주요 수치 컬럼 평균:")

        for col in numeric_cols[:12]:
            values = pd.to_numeric(df[col], errors="coerce")

            if values.notna().sum() > 0:
                summary_lines.append(f"- {col}: 평균 {values.mean():,.0f}")

    return {
        "status": "success",
        "summary_text": "\n".join(summary_lines),
        "row_count": len(df),
        "columns": list(df.columns),
    }


def get_market_data_for_analysis(location_keyword=None, district_keyword=None):
    """
    Streamlit 앱에서 호출할 최종 함수.
    """
    df, file_path = read_market_data()

    if df.empty:
        return {
            "data_loaded": False,
            "file_path": str(file_path) if file_path else None,
            "summary_text": "상권분석용 CSV 또는 Excel 파일을 찾지 못했습니다.",
            "filtered_row_count": 0,
            "raw_data": pd.DataFrame(),
        }

    filtered_df = filter_market_data(
        df,
        location_keyword=location_keyword,
        district_keyword=district_keyword,
    )

    if filtered_df.empty:
        summary = summarize_market_data(df)

        return {
            "data_loaded": True,
            "file_path": str(file_path),
            "summary_text": (
                "입력 지역과 정확히 일치하는 데이터는 찾지 못했습니다. "
                "전체 상권 데이터를 참고합니다.\n\n"
                + summary["summary_text"]
            ),
            "filtered_row_count": 0,
            "raw_data": df,
        }

    summary = summarize_market_data(filtered_df)

    return {
        "data_loaded": True,
        "file_path": str(file_path),
        "summary_text": summary["summary_text"],
        "filtered_row_count": len(filtered_df),
        "raw_data": filtered_df,
    }


if __name__ == "__main__":
    result = get_market_data_for_analysis(location_keyword="길동", district_keyword="길동")

    print("데이터 로딩:", result["data_loaded"])
    print("파일 경로:", result["file_path"])
    print("필터링 행 수:", result["filtered_row_count"])
    print()
    print(result["summary_text"][:1500])