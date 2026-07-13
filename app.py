from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from html import escape as html_escape
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

try:
    from huggingface_hub import InferenceClient
except Exception:
    InferenceClient = None


# =========================================================
# 0. 기본 설정
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
GENERATED_IMAGE_DIR = BASE_DIR / "generated_images"

if load_dotenv is not None:
    # 로컬 실행용이다. Streamlit Community Cloud에서는 Secrets 값을 우선 사용한다.
    load_dotenv(BASE_DIR / ".env")


def get_secret(name: str, default: str = "") -> str:
    """
    Streamlit Community Cloud Secrets와 로컬 환경변수를 모두 지원한다.
    - 배포 환경: st.secrets[name]
    - 로컬 환경: .env 또는 OS 환경변수
    """
    try:
        value = st.secrets.get(name)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, default)


DEFAULT_GEMINI_KEY = (
    get_secret("GEMINI_API_KEY")
    or get_secret("GOOGLE_API_KEY")
)
DEFAULT_GEMINI_MODEL = get_secret("GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_HF_TOKEN = (
    get_secret("HUGGINGFACEHUB_API_TOKEN")
    or get_secret("HF_TOKEN")
    or get_secret("HUGGINGFACE_API_KEY")
)
DEFAULT_HF_MODEL = get_secret("HF_MODEL", "black-forest-labs/FLUX.1-schnell")

SEOUL_GU_LIST = [
    "강남구", "강동구", "강북구", "강서구", "관악구", "광진구", "구로구", "금천구", "노원구", "도봉구",
    "동대문구", "동작구", "마포구", "서대문구", "서초구", "성동구", "성북구", "송파구", "양천구", "영등포구",
    "용산구", "은평구", "종로구", "중구", "중랑구"
]


st.set_page_config(
    page_title="NEXT-SPOT | Data-based AI 상권분석",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 1. CSS
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Noto Sans KR', sans-serif; }
    .block-container { padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1500px; }
    [data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #e5e7eb; }
    [data-testid="stSidebar"] > div:first-child { padding-top:1.8rem; }

    .topbar {
        height:58px; border-bottom:1px solid #e5e7eb; display:flex; align-items:center;
        justify-content:space-between; margin:-1.3rem -1rem 2rem -1rem; padding:0 1.4rem; background:#ffffff;
    }
    .topbar-left { font-weight:800; color:#1E3A8A; font-size:18px; }
    .topbar-right { color:#374151; font-weight:700; font-size:14px; }
    .brand-title { font-size:25px; font-weight:800; color:#1E3A8A; line-height:1.1; margin-bottom:0; }
    .brand-subtitle { color:#4b5563; font-size:14px; margin-top:4px; margin-bottom:26px; }
    .page-title { font-size:32px; font-weight:800; color:#0f172a; margin-bottom:8px; }
    .page-subtitle { color:#475569; font-size:17px; margin-bottom:28px; }
    .section-title { font-size:22px; font-weight:800; color:#0f172a; margin-top:28px; margin-bottom:12px; }

    .metric-card {
        background:#ffffff; border:1px solid #e5e7eb; border-radius:18px; padding:24px;
        box-shadow:0 2px 10px rgba(15,23,42,0.04); min-height:145px;
    }
    .metric-label { color:#334155; font-size:14px; font-weight:800; margin-bottom:16px; }
    .metric-value { font-size:clamp(24px,2.2vw,31px); font-weight:800; color:#0f172a; letter-spacing:-1px; line-height:1.25; word-break:keep-all; overflow-wrap:anywhere; }
    .metric-caption { color:#4f46e5; font-size:13px; font-weight:700; margin-top:12px; }
    .soft-card { background:#ffffff; border:1px solid #e5e7eb; border-radius:18px; padding:22px; box-shadow:0 2px 10px rgba(15,23,42,0.04); }
    .dark-panel { background:linear-gradient(135deg,#111827 0%,#1e1b4b 100%); border-radius:22px; color:white; padding:30px; min-height:440px; }
    .notice-box { background:#eef2ff; border:1px solid #c7d2fe; color:#312e81; border-radius:14px; padding:17px; font-size:14px; line-height:1.75; }
    .gray-box { background:#f8fafc; border:1px solid #e2e8f0; color:#475569; border-radius:14px; padding:17px; font-size:14px; line-height:1.75; }
    .green-box { background:#f0fdf4; border:1px solid #bbf7d0; color:#14532d; border-radius:14px; padding:17px; font-size:14px; line-height:1.75; }
    .red-box { background:#fef2f2; border:1px solid #fecaca; color:#7f1d1d; border-radius:14px; padding:17px; font-size:14px; line-height:1.75; }
    .tag { display:inline-block; padding:6px 10px; border-radius:8px; background:#eef2ff; color:#4f46e5; font-size:12px; font-weight:800; margin-right:6px; margin-bottom:6px; }
    .score-badge { display:inline-block; padding:7px 12px; border-radius:999px; background:#eef2ff; color:#4f46e5; font-size:13px; font-weight:800; }
    .small-muted { color:#64748b; font-size:13px; }
    .bar-bg { width:100%; height:10px; background:#eef2f7; border-radius:999px; overflow:hidden; margin:6px 0 14px 0; }
    .bar-fill { height:10px; background:linear-gradient(90deg,#6366f1,#7c3aed); border-radius:999px; }
    div.stButton > button { width:100%; border-radius:12px; border:1px solid #e5e7eb; padding:0.72rem 1rem; font-weight:800; }
    div.stButton > button:hover { border-color:#7c3aed; color:#6d28d9; }
    .stTextInput input, .stSelectbox div, .stMultiSelect div, .stNumberInput input { border-radius:12px !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 2. 세션 상태
# =========================================================

for key, default in {
    "analysis": None,
    "last_inputs": {},
    "model_used": None,
    "hf_image_path": None,
    "hf_image_prompt": None,
    "hf_image_model_used": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# =========================================================
# 3. 공통 유틸
# =========================================================

def e(value: Any) -> str:
    return html_escape(str(value)) if value is not None else ""


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        if isinstance(value, str):
            value = value.replace(",", "").replace("원", "").replace("%", "").strip()
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    return int(round(safe_float(value, default)))


def format_won(value: Any) -> str:
    value = safe_float(value)
    if value <= 0:
        return "데이터 확인 필요"
    if value >= 100_000_000:
        return f"{value / 100_000_000:.1f}억 원"
    if value >= 10_000:
        return f"{value / 10_000:.1f}만 원"
    return f"{value:,.0f}원"


def format_people(value: Any) -> str:
    value = safe_int(value)
    if value <= 0:
        return "데이터 확인 필요"
    return f"{value:,}명"


def format_count(value: Any, unit: str = "건") -> str:
    value = safe_int(value)
    if value <= 0:
        return "데이터 확인 필요"
    return f"{value:,}{unit}"


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", str(value).strip().lower())


def expand_location_keywords(location: str, selected_gu: str | None = None) -> list[str]:
    raw = [location or "", selected_gu or ""]
    expanded: list[str] = []

    for item in raw:
        item = str(item).strip()
        if not item:
            continue
        expanded.append(item)
        for suffix in ["동", "역", "구", "로", "길"]:
            if item.endswith(suffix) and len(item) > len(suffix):
                expanded.append(item[:-len(suffix)])

    return list(dict.fromkeys([normalize_text(x) for x in expanded if x]))


# =========================================================
# 4. 로컬 CSV / Excel 데이터 로더
# =========================================================

EXCLUDED_DIR_NAMES = {".venv", "venv", "__pycache__", ".git", "generated_images"}
DATA_EXTENSIONS = {".csv", ".xlsx", ".xls"}

TEXT_COL_HINTS = [
    "자치구", "시군구", "행정동", "법정동", "상권", "상권명", "상권_코드_명", "도로명", "주소", "rdnm", "lno", "trdar", "dong", "gu"
]
CATEGORY_COL_HINTS = [
    "서비스_업종_코드_명", "업종", "상권업종", "업태", "inds", "category", "메뉴", "품목", "분류"
]
FOOT_TRAFFIC_HINTS = ["유동인구", "생활인구", "길단위", "flpop", "population", "인구수"]
SALES_AMOUNT_HINTS = ["매출금액", "매출_금액", "당월_매출", "sales_amount", "sale_amt", "amount", "금액"]
SALES_COUNT_HINTS = ["매출건수", "매출_건수", "결제건수", "건수", "sales_count", "cnt"]
STORE_COUNT_HINTS = ["점포수", "점포_수", "상가수", "store_count", "stor_co", "similar"]


def should_skip_path(path: Path) -> bool:
    return any(part in EXCLUDED_DIR_NAMES for part in path.parts)


@st.cache_data(show_spinner=False)
def discover_project_files(base_dir_text: str) -> list[str]:
    base_dir = Path(base_dir_text)
    files: list[Path] = []

    search_roots = [base_dir, base_dir / "data"]
    for root in search_roots:
        if not root.exists():
            continue
        for file in root.rglob("*"):
            if should_skip_path(file):
                continue
            if file.is_file() and file.suffix.lower() in DATA_EXTENSIONS:
                files.append(file)

    files = sorted(set(files), key=lambda x: (0 if "data" in str(x).lower() else 1, x.name.lower()))
    return [str(x) for x in files]


@st.cache_data(show_spinner=False)
def read_data_file(file_path_text: str) -> tuple[pd.DataFrame, str | None]:
    file_path = Path(file_path_text)
    suffix = file_path.suffix.lower()

    try:
        if suffix == ".csv":
            last_error: Exception | None = None
            for encoding in ["utf-8-sig", "cp949", "euc-kr", "utf-8"]:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
                    return clean_dataframe(df), None
                except UnicodeDecodeError as err:
                    last_error = err
            return clean_dataframe(pd.read_csv(file_path, low_memory=False)), None

        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(file_path)
            return clean_dataframe(df), None

        return pd.DataFrame(), f"지원하지 않는 파일 형식: {suffix}"

    except Exception as err:
        return pd.DataFrame(), str(err)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()

    return df


def lower_col(col: str) -> str:
    return normalize_text(col)


def find_columns_by_hints(df: pd.DataFrame, hints: list[str], exclude_hints: list[str] | None = None) -> list[str]:
    exclude_hints = exclude_hints or []
    cols: list[str] = []

    for col in df.columns:
        col_l = lower_col(col)
        if any(normalize_text(h) in col_l for h in hints) and not any(normalize_text(eh) in col_l for eh in exclude_hints):
            cols.append(col)

    return cols


def numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")


def filter_dataframe_by_keywords(df: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    if df.empty or not keywords:
        return df

    text_cols = find_columns_by_hints(df, TEXT_COL_HINTS)
    if not text_cols:
        text_cols = list(df.select_dtypes(include=["object"]).columns)

    if not text_cols:
        return df

    mask = pd.Series(False, index=df.index)
    for col in text_cols:
        values = df[col].astype(str).map(normalize_text)
        for keyword in keywords:
            mask = mask | values.str.contains(keyword, na=False, regex=False)

    return df[mask].copy()


def filter_dataframe_by_business(df: pd.DataFrame, business_type: str) -> pd.DataFrame:
    if df.empty or not business_type:
        return pd.DataFrame()

    business_terms = [normalize_text(x) for x in re.split(r"[,/·\s]+", business_type) if x.strip()]
    if not business_terms:
        business_terms = [normalize_text(business_type)]

    category_cols = find_columns_by_hints(df, CATEGORY_COL_HINTS)
    if not category_cols:
        category_cols = list(df.select_dtypes(include=["object"]).columns)

    mask = pd.Series(False, index=df.index)
    for col in category_cols:
        values = df[col].astype(str).map(normalize_text)
        for term in business_terms:
            if len(term) >= 2:
                mask = mask | values.str.contains(term, na=False, regex=False)

    return df[mask].copy()


def sum_relevant_columns(df: pd.DataFrame, hints: list[str], exclude_hints: list[str] | None = None, preferred_hints: list[str] | None = None) -> tuple[float, list[str]]:
    if df.empty:
        return 0.0, []

    cols = find_columns_by_hints(df, hints, exclude_hints)
    if preferred_hints:
        preferred = [col for col in cols if any(normalize_text(h) in lower_col(col) for h in preferred_hints)]
        if preferred:
            cols = preferred

    usable_cols: list[str] = []
    total = 0.0

    for col in cols:
        series = numeric_series(df, col)
        if series.notna().sum() > 0:
            usable_cols.append(col)
            total += float(series.fillna(0).sum())

    return total, usable_cols


def top_value_counts(df: pd.DataFrame, hints: list[str], top_n: int = 10) -> dict[str, int]:
    if df.empty:
        return {}

    cols = find_columns_by_hints(df, hints)
    if not cols:
        return {}

    col = cols[0]
    counts = df[col].replace({"nan": None, "None": None}).dropna().astype(str).value_counts().head(top_n)
    return {str(k): int(v) for k, v in counts.items()}


def detect_weekend_ratio(df: pd.DataFrame) -> tuple[float, list[str]]:
    if df.empty:
        return 0.0, []

    weekday_tokens = ["월", "화", "수", "목", "금", "토", "일"]
    day_cols = []
    for col in df.columns:
        col_l = lower_col(col)
        if any(day in col_l for day in weekday_tokens) and any(h in col_l for h in ["유동", "인구", "flpop", "sales", "매출"]):
            day_cols.append(col)

    if not day_cols:
        return 0.0, []

    total = 0.0
    weekend = 0.0
    for col in day_cols:
        col_sum = float(numeric_series(df, col).fillna(0).sum())
        total += col_sum
        if "토" in lower_col(col) or "일" in lower_col(col) or "주말" in lower_col(col):
            weekend += col_sum

    if total <= 0:
        return 0.0, day_cols

    return weekend / total * 100, day_cols


def detect_peak_time(df: pd.DataFrame) -> tuple[str, dict[str, float]]:
    if df.empty:
        return "데이터 확인 필요", {}

    time_cols = []
    for col in df.columns:
        col_l = lower_col(col)
        if any(token in col_l for token in ["시간대", "time", "시_"]) and any(token in col_l for token in ["유동", "인구", "매출", "flpop", "sales"]):
            series = numeric_series(df, col)
            if series.notna().sum() > 0:
                time_cols.append(col)

    if not time_cols:
        return "데이터 확인 필요", {}

    sums = {col: float(numeric_series(df, col).fillna(0).sum()) for col in time_cols}
    peak_col = max(sums, key=sums.get)
    return peak_col, sums


def detect_demographics(df: pd.DataFrame) -> dict[str, Any]:
    age_groups = {"10대": 0.0, "20대": 0.0, "30대": 0.0, "40대 이상": 0.0}
    female_total = 0.0
    male_total = 0.0

    if df.empty:
        return {"age": age_groups, "female": 0, "male": 0}

    for col in df.columns:
        col_l = lower_col(col)
        series = numeric_series(df, col)
        if series.notna().sum() == 0:
            continue

        value = float(series.fillna(0).sum())
        if "10대" in col_l or "10" in col_l and "age" in col_l:
            age_groups["10대"] += value
        elif "20대" in col_l or "20" in col_l and "age" in col_l:
            age_groups["20대"] += value
        elif "30대" in col_l or "30" in col_l and "age" in col_l:
            age_groups["30대"] += value
        elif any(token in col_l for token in ["40대", "50대", "60대", "40", "50", "60"]):
            if "age" in col_l or "대" in col_l or "연령" in col_l:
                age_groups["40대 이상"] += value

        if any(token in col_l for token in ["여성", "여자", "female", "fml"]):
            female_total += value
        if any(token in col_l for token in ["남성", "남자", "male", "ml"]):
            male_total += value

    age_sum = sum(age_groups.values())
    if age_sum > 0:
        age_groups = {k: round(v / age_sum * 100) for k, v in age_groups.items()}
        diff = 100 - sum(age_groups.values())
        age_groups["20대"] = max(0, age_groups["20대"] + diff)
    else:
        age_groups = {k: 0 for k in age_groups}

    gender_sum = female_total + male_total
    if gender_sum > 0:
        female = round(female_total / gender_sum * 100)
        male = 100 - female
    else:
        female = 0
        male = 0

    return {"age": age_groups, "female": female, "male": male}



BUSINESS_CATEGORY_ALIASES = {
    "카페": ["커피-음료", "카페", "커피", "음료"],
    "커피": ["커피-음료", "커피", "카페"],
    "디저트": ["커피-음료", "제과점", "베이커리", "디저트"],
    "베이커리": ["제과점", "베이커리", "빵"],
    "음식점": ["한식음식점", "중식음식점", "일식음식점", "양식음식점", "분식전문점"],
    "한식": ["한식음식점"],
    "중식": ["중식음식점"],
    "일식": ["일식음식점"],
    "양식": ["양식음식점"],
    "편의점": ["편의점"],
    "의류": ["일반의류", "의류"],
    "미용": ["미용실", "네일숍", "피부관리실"],
}


def classify_market_file(df: pd.DataFrame) -> str:
    """서울 상권 데이터 파일의 역할을 컬럼 구조로 판별한다."""
    columns = set(map(str, df.columns))

    if {"TOT_FLPOP_CO", "TRDAR_CD", "TRDAR_CD_NM"}.issubset(columns):
        return "foot_traffic"
    if {"THSMON_SELNG_AMT", "THSMON_SELNG_CO", "SVC_INDUTY_CD_NM"}.issubset(columns):
        return "sales"
    if {"STOR_CO", "SVC_INDUTY_CD_NM", "TRDAR_CD"}.issubset(columns):
        return "stores"
    return "other"


def expand_business_terms(business_type: str) -> list[str]:
    """
    사용자 표현을 서울 상권 데이터의 서비스 업종명으로 확장한다.
    예: 카페 -> 커피-음료
    """
    raw_terms = [
        normalize_text(x)
        for x in re.split(r"[,/·\s]+", str(business_type or ""))
        if str(x).strip()
    ]
    normalized_full = normalize_text(business_type or "")
    if normalized_full:
        raw_terms.append(normalized_full)

    expanded: list[str] = []
    for term in raw_terms:
        if len(term) >= 2:
            expanded.append(term)

        for alias_key, aliases in BUSINESS_CATEGORY_ALIASES.items():
            key_n = normalize_text(alias_key)
            if key_n in term or term in key_n:
                expanded.extend(normalize_text(alias) for alias in aliases)

    return list(dict.fromkeys(term for term in expanded if len(term) >= 2))


def filter_business_rows_exact(df: pd.DataFrame, business_type: str) -> pd.DataFrame:
    """서비스 업종명 컬럼에서 사용자 업종과 대응되는 행만 추출한다."""
    if df is None or df.empty or "SVC_INDUTY_CD_NM" not in df.columns:
        return pd.DataFrame()

    terms = expand_business_terms(business_type)
    if not terms:
        return pd.DataFrame()

    values = df["SVC_INDUTY_CD_NM"].astype(str).map(normalize_text)
    mask = pd.Series(False, index=df.index)

    for term in terms:
        mask = mask | values.str.contains(term, na=False, regex=False)

    return df.loc[mask].copy()


def select_latest_common_quarter(role_frames: dict[str, pd.DataFrame]) -> int | None:
    """
    유동인구·매출·점포 데이터에 공통으로 존재하는 가장 최신 분기를 선택한다.
    데이터 기간이 다른 파일을 그대로 합산하지 않는다.
    """
    quarter_sets: list[set[int]] = []

    for role in ("foot_traffic", "sales", "stores"):
        frame = role_frames.get(role, pd.DataFrame())
        if frame.empty or "STDR_YYQU_CD" not in frame.columns:
            continue

        values = pd.to_numeric(frame["STDR_YYQU_CD"], errors="coerce").dropna().astype(int)
        if not values.empty:
            quarter_sets.append(set(values.tolist()))

    if not quarter_sets:
        return None

    common = set.intersection(*quarter_sets) if len(quarter_sets) >= 2 else quarter_sets[0]
    if common:
        return max(common)

    # 공통 분기가 없으면 각 파일 최신 분기 중 가장 오래된 값을 사용하되,
    # 실제 존재하지 않는 분기 합산을 방지하기 위해 분석 신뢰도를 낮춘다.
    return min(max(values) for values in quarter_sets if values)


def filter_quarter(df: pd.DataFrame, quarter_code: int | None) -> pd.DataFrame:
    if df is None or df.empty or quarter_code is None or "STDR_YYQU_CD" not in df.columns:
        return df.copy() if df is not None else pd.DataFrame()

    quarter_values = pd.to_numeric(df["STDR_YYQU_CD"], errors="coerce")
    return df.loc[quarter_values == int(quarter_code)].copy()


def quarter_label(quarter_code: int | None) -> str:
    if not quarter_code:
        return "기준 분기 확인 필요"

    text = str(int(quarter_code))
    if len(text) == 5:
        return f"{text[:4]}년 {text[4]}분기"
    return text


def safe_sum_column(df: pd.DataFrame, column: str) -> float:
    if df is None or df.empty or column not in df.columns:
        return 0.0
    return float(numeric_series(df, column).fillna(0).sum())


def build_market_dataset(
    location: str,
    selected_gu: str,
    business_type: str,
    manual_uploads: list[Any] | None = None,
) -> dict[str, Any]:
    """
    서로 다른 성격의 공공데이터를 한 DataFrame으로 합치지 않는다.
    유동인구·매출·점포 테이블을 역할별로 분리해 보관한다.
    """
    keywords = expand_location_keywords(location, selected_gu)
    discovered = discover_project_files(str(BASE_DIR))

    file_entries: list[dict[str, Any]] = []
    role_frame_lists: dict[str, list[pd.DataFrame]] = {
        "foot_traffic": [],
        "sales": [],
        "stores": [],
        "other": [],
    }
    errors: list[str] = []
    raw_row_count = 0

    for file_path_text in discovered:
        df, err = read_data_file(file_path_text)
        if err:
            errors.append(f"{Path(file_path_text).name}: {err}")
            continue
        if df.empty:
            continue

        raw_row_count += len(df)
        role = classify_market_file(df)
        filtered = filter_dataframe_by_keywords(df, keywords)
        business_filtered = (
            filter_business_rows_exact(filtered, business_type)
            if not filtered.empty and role in {"sales", "stores"}
            else pd.DataFrame()
        )

        if not filtered.empty:
            role_frame_lists.setdefault(role, []).append(filtered)

        file_entries.append({
            "file_name": Path(file_path_text).name,
            "role": role,
            "rows": len(df),
            "cols": len(df.columns),
            "matched_rows": len(filtered),
            "business_rows": len(business_filtered),
            "columns": list(df.columns),
            "raw_df": df,
            "filtered_df": filtered,
        })

    # 공개 버전에서는 manual_uploads가 None이지만, 함수 호환성은 유지한다.
    if manual_uploads:
        for upload in manual_uploads:
            try:
                suffix = Path(upload.name).suffix.lower()
                if suffix == ".csv":
                    df = pd.read_csv(upload, encoding="utf-8-sig", low_memory=False)
                elif suffix in {".xlsx", ".xls"}:
                    df = pd.read_excel(upload)
                else:
                    continue

                df = clean_dataframe(df)
                raw_row_count += len(df)
                role = classify_market_file(df)
                filtered = filter_dataframe_by_keywords(df, keywords)
                business_filtered = (
                    filter_business_rows_exact(filtered, business_type)
                    if not filtered.empty and role in {"sales", "stores"}
                    else pd.DataFrame()
                )

                if not filtered.empty:
                    role_frame_lists.setdefault(role, []).append(filtered)

                file_entries.append({
                    "file_name": upload.name,
                    "role": role,
                    "rows": len(df),
                    "cols": len(df.columns),
                    "matched_rows": len(filtered),
                    "business_rows": len(business_filtered),
                    "columns": list(df.columns),
                    "raw_df": df,
                    "filtered_df": filtered,
                })
            except Exception as err:
                errors.append(f"{upload.name}: {err}")

    role_frames: dict[str, pd.DataFrame] = {}
    for role, frames in role_frame_lists.items():
        role_frames[role] = (
            pd.concat(frames, ignore_index=True, sort=False)
            if frames
            else pd.DataFrame()
        )

    # 기존 화면 코드와의 호환용이다. 지표 계산에는 사용하지 않는다.
    non_empty_filtered = [
        frame for role, frame in role_frames.items()
        if role != "other" and not frame.empty
    ]
    filtered_combined = (
        pd.concat(non_empty_filtered, ignore_index=True, sort=False)
        if non_empty_filtered
        else pd.DataFrame()
    )

    return {
        "files": file_entries,
        "errors": errors,
        "role_frames": role_frames,
        "filtered_combined": filtered_combined,
        "raw_combined": pd.DataFrame(),
        "raw_row_count": raw_row_count,
        "keywords": keywords,
    }


def summarize_market_dataset(
    dataset: dict[str, Any],
    business_type: str,
    expected_price: int,
) -> dict[str, Any]:
    """
    파일별 공식 핵심 컬럼만 사용해 지표를 계산한다.

    - 유동인구: TOT_FLPOP_CO
    - 매출: THSMON_SELNG_AMT
    - 결제 건수: THSMON_SELNG_CO
    - 점포 수: STOR_CO
    """
    role_frames = dataset.get("role_frames", {})
    quarter_code = select_latest_common_quarter(role_frames)

    foot_df = filter_quarter(role_frames.get("foot_traffic", pd.DataFrame()), quarter_code)
    sales_df = filter_quarter(role_frames.get("sales", pd.DataFrame()), quarter_code)
    stores_df = filter_quarter(role_frames.get("stores", pd.DataFrame()), quarter_code)

    target_sales_df = filter_business_rows_exact(sales_df, business_type)
    target_stores_df = filter_business_rows_exact(stores_df, business_type)

    foot_total = safe_sum_column(foot_df, "TOT_FLPOP_CO")

    # 사용자 업종 분석이므로 화면의 추정 매출·객단가는 선택 업종 기준으로 계산한다.
    target_sales_total = safe_sum_column(target_sales_df, "THSMON_SELNG_AMT")
    target_sales_count = safe_sum_column(target_sales_df, "THSMON_SELNG_CO")
    avg_payment = (
        int(target_sales_total / target_sales_count)
        if target_sales_total > 0 and target_sales_count > 0
        else 0
    )

    market_sales_total = safe_sum_column(sales_df, "THSMON_SELNG_AMT")
    market_sales_count = safe_sum_column(sales_df, "THSMON_SELNG_CO")

    store_count_total = safe_sum_column(stores_df, "STOR_CO")
    target_store_count = safe_sum_column(target_stores_df, "STOR_CO")
    competition_ratio = (
        round(target_store_count / store_count_total * 100, 2)
        if store_count_total > 0
        else 0
    )

    # 시간대·주말 지표는 유동인구 파일만 사용한다.
    time_columns = {
        "TMZON_00_06_FLPOP_CO": "00~06시",
        "TMZON_06_11_FLPOP_CO": "06~11시",
        "TMZON_11_14_FLPOP_CO": "11~14시",
        "TMZON_14_17_FLPOP_CO": "14~17시",
        "TMZON_17_21_FLPOP_CO": "17~21시",
        "TMZON_21_24_FLPOP_CO": "21~24시",
    }
    time_sums = {
        label: safe_sum_column(foot_df, column)
        for column, label in time_columns.items()
        if column in foot_df.columns
    }
    peak_time = (
        max(time_sums, key=time_sums.get)
        if time_sums and max(time_sums.values()) > 0
        else "데이터 확인 필요"
    )

    weekday_columns = [
        "MON_FLPOP_CO", "TUES_FLPOP_CO", "WED_FLPOP_CO",
        "THUR_FLPOP_CO", "FRI_FLPOP_CO", "SAT_FLPOP_CO", "SUN_FLPOP_CO",
    ]
    weekday_total = sum(safe_sum_column(foot_df, col) for col in weekday_columns)
    weekend_total = (
        safe_sum_column(foot_df, "SAT_FLPOP_CO")
        + safe_sum_column(foot_df, "SUN_FLPOP_CO")
    )
    weekend_ratio = (
        round(weekend_total / weekday_total * 100, 1)
        if weekday_total > 0
        else 0
    )

    # 성별·연령 비중
    male = safe_sum_column(foot_df, "ML_FLPOP_CO")
    female = safe_sum_column(foot_df, "FML_FLPOP_CO")
    gender_total = male + female

    age_values = {
        "10대": safe_sum_column(foot_df, "AGRDE_10_FLPOP_CO"),
        "20대": safe_sum_column(foot_df, "AGRDE_20_FLPOP_CO"),
        "30대": safe_sum_column(foot_df, "AGRDE_30_FLPOP_CO"),
        "40대 이상": (
            safe_sum_column(foot_df, "AGRDE_40_FLPOP_CO")
            + safe_sum_column(foot_df, "AGRDE_50_FLPOP_CO")
            + safe_sum_column(foot_df, "AGRDE_60_ABOVE_FLPOP_CO")
        ),
    }
    age_total = sum(age_values.values())
    age_percent = (
        {key: round(value / age_total * 100) for key, value in age_values.items()}
        if age_total > 0
        else {key: 0 for key in age_values}
    )

    demographics = {
        "age": age_percent,
        "female": round(female / gender_total * 100) if gender_total > 0 else 0,
        "male": round(male / gender_total * 100) if gender_total > 0 else 0,
    }

    # 점포 수 기준 상위 업종
    if not stores_df.empty and {"SVC_INDUTY_CD_NM", "STOR_CO"}.issubset(stores_df.columns):
        category_series = (
            stores_df.assign(_stor=numeric_series(stores_df, "STOR_CO").fillna(0))
            .groupby("SVC_INDUTY_CD_NM", dropna=True)["_stor"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )
        top_categories = {
            str(name): int(round(value))
            for name, value in category_series.items()
        }
    else:
        top_categories = {}

    # 상권별 유동인구 상위 지역
    if not foot_df.empty and {"TRDAR_CD_NM", "TOT_FLPOP_CO"}.issubset(foot_df.columns):
        area_series = (
            foot_df.assign(_foot=numeric_series(foot_df, "TOT_FLPOP_CO").fillna(0))
            .groupby("TRDAR_CD_NM", dropna=True)["_foot"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )
        top_areas = {
            str(name): int(round(value))
            for name, value in area_series.items()
        }
    else:
        top_areas = {}

    target_categories = []
    if not target_sales_df.empty and "SVC_INDUTY_CD_NM" in target_sales_df.columns:
        target_categories = sorted(
            target_sales_df["SVC_INDUTY_CD_NM"].dropna().astype(str).unique().tolist()
        )

    required_checks = {
        "유동인구": foot_total > 0,
        "선택 업종 매출": target_sales_total > 0,
        "선택 업종 결제 건수": target_sales_count > 0,
        "전체 점포 수": store_count_total > 0,
        "선택 업종 점포 수": target_store_count > 0,
        "공통 기준 분기": quarter_code is not None,
    }
    data_confidence_score = round(
        sum(required_checks.values()) / len(required_checks) * 100
    )

    row_count = len(foot_df) + len(sales_df) + len(stores_df)

    return {
        "row_count": row_count,
        "raw_row_count": int(dataset.get("raw_row_count", 0)),
        "file_count": len(dataset.get("files", [])),
        "matched_file_count": sum(
            1 for file in dataset.get("files", [])
            if file.get("matched_rows", 0) > 0
        ),
        "data_quarter": int(quarter_code) if quarter_code else None,
        "data_quarter_label": quarter_label(quarter_code),
        "data_confidence_score": data_confidence_score,
        "data_checks": required_checks,
        "estimated_foot_traffic_total": int(round(foot_total)),
        "estimated_sales_total": int(round(target_sales_total)),
        "estimated_sales_count": int(round(target_sales_count)),
        "market_sales_total": int(round(market_sales_total)),
        "market_sales_count": int(round(market_sales_count)),
        "store_count_total": int(round(store_count_total)),
        "target_store_count": int(round(target_store_count)),
        "competition_ratio": competition_ratio,
        "avg_payment": avg_payment,
        "expected_price": expected_price,
        "weekend_ratio": weekend_ratio,
        "peak_time": peak_time,
        "top_categories": top_categories,
        "top_areas": top_areas,
        "demographics": demographics,
        "target_categories": target_categories,
        "used_columns": {
            "foot_traffic": ["TOT_FLPOP_CO"] if "TOT_FLPOP_CO" in foot_df.columns else [],
            "sales_amount": ["THSMON_SELNG_AMT"] if "THSMON_SELNG_AMT" in sales_df.columns else [],
            "sales_count": ["THSMON_SELNG_CO"] if "THSMON_SELNG_CO" in sales_df.columns else [],
            "store_count": ["STOR_CO"] if "STOR_CO" in stores_df.columns else [],
            "weekend": [
                col for col in ["SAT_FLPOP_CO", "SUN_FLPOP_CO"]
                if col in foot_df.columns
            ],
        },
        "time_sums": dict(
            sorted(time_sums.items(), key=lambda item: item[1], reverse=True)
        ),
        "source_row_counts": {
            "foot_traffic": len(foot_df),
            "sales": len(sales_df),
            "stores": len(stores_df),
            "target_sales": len(target_sales_df),
            "target_stores": len(target_stores_df),
        },
    }


def calculate_fit_score(summary: dict[str, Any], expected_price: int) -> dict[str, Any]:
    foot_traffic = safe_int(summary.get("estimated_foot_traffic_total", 0))
    sales_total = safe_int(summary.get("estimated_sales_total", 0))
    store_count_total = safe_int(summary.get("store_count_total", 0))
    target_store_count = safe_int(summary.get("target_store_count", 0))
    competition_ratio = safe_float(summary.get("competition_ratio", 0))
    avg_payment = safe_int(summary.get("avg_payment", 0))

    if foot_traffic <= 0:
        traffic_score = 45
    else:
        traffic_score = min(100, 42 + math.log10(foot_traffic + 1) * 10)

    if sales_total <= 0:
        sales_score = 45
    else:
        sales_score = min(100, 38 + math.log10(sales_total + 1) * 6)

    if expected_price <= 0 or avg_payment <= 0:
        price_score = 55
    else:
        price_gap = abs(avg_payment - expected_price) / max(expected_price, 1)
        if price_gap <= 0.20:
            price_score = 92
        elif price_gap <= 0.50:
            price_score = 76
        elif price_gap <= 1.00:
            price_score = 61
        else:
            price_score = 46

    if store_count_total <= 0:
        competition_score = 45
    elif target_store_count == 0:
        competition_score = 58
    elif competition_ratio <= 3:
        competition_score = 72
    elif competition_ratio <= 10:
        competition_score = 86
    elif competition_ratio <= 20:
        competition_score = 69
    else:
        competition_score = 50

    if store_count_total <= 0:
        density_score = 55
    elif store_count_total <= 50:
        density_score = 63
    elif store_count_total <= 300:
        density_score = 81
    elif store_count_total <= 1000:
        density_score = 74
    else:
        density_score = 61

    final_score = (
        traffic_score * 0.25
        + sales_score * 0.25
        + price_score * 0.15
        + competition_score * 0.25
        + density_score * 0.10
    )

    return {
        "final_score": round(final_score, 1),
        "traffic_score": round(traffic_score, 1),
        "sales_score": round(sales_score, 1),
        "price_score": round(price_score, 1),
        "competition_score": round(competition_score, 1),
        "density_score": round(density_score, 1),
    }


def get_fit_label(score: Any) -> str:
    score = safe_float(score)
    if score >= 85:
        return "매우 적합"
    if score >= 70:
        return "적합"
    if score >= 55:
        return "보통"
    if score >= 40:
        return "주의 필요"
    return "부적합 가능성 높음"


def make_data_context(dataset: dict[str, Any], summary: dict[str, Any], score_result: dict[str, Any], inputs: dict[str, Any]) -> str:
    file_lines = []
    for f in dataset.get("files", [])[:12]:
        file_lines.append(
            f"- {f['file_name']}: 전체 {f['rows']:,}행, 지역 필터 {f['matched_rows']:,}행, 업종 필터 {f['business_rows']:,}행"
        )

    top_categories = summary.get("top_categories", {})
    category_lines = [f"- {k}: {v:,}건" for k, v in list(top_categories.items())[:10]] or ["- 데이터 확인 필요"]

    top_areas = summary.get("top_areas", {})
    area_lines = [f"- {k}: {v:,}건" for k, v in list(top_areas.items())[:10]] or ["- 데이터 확인 필요"]

    used_cols = summary.get("used_columns", {})
    used_col_lines = []
    for key, cols in used_cols.items():
        if cols:
            used_col_lines.append(f"- {key}: {', '.join(map(str, cols[:8]))}")

    return f"""
[사용자 입력값]
- 분석 지역/상권 키워드: {inputs.get('location')}
- 기준 자치구: {inputs.get('selected_gu')}
- 상권 유형: {inputs.get('market_type')}
- 예정 업종: {inputs.get('business_type')}
- 타깃 고객: {inputs.get('target_customer')}
- 공간 분위기: {inputs.get('space_mood')}
- 예상 평균 판매가: {inputs.get('expected_price'):,}원
- 예상 월 임대료: {inputs.get('monthly_rent'):,}원
- 예상 매장 면적: {inputs.get('space_size')}평
- 운영 목표: {inputs.get('operation_goal')}

[불러온 공공데이터 파일]
{chr(10).join(file_lines) if file_lines else '- 파일 없음'}

[지역 필터링 및 데이터 요약]
- 분석에 사용한 행 수: {summary.get('row_count', 0):,}행
- 원본 전체 행 수: {summary.get('raw_row_count', 0):,}행
- 불러온 데이터 파일 수: {summary.get('file_count', 0):,}개
- 지역 키워드와 직접 매칭된 파일 수: {summary.get('matched_file_count', 0):,}개
- 추정 유동인구 합계: {summary.get('estimated_foot_traffic_total', 0):,}
- 추정 매출 합계: {summary.get('estimated_sales_total', 0):,}원
- 추정 매출/결제 건수: {summary.get('estimated_sales_count', 0):,}건
- 점포 수 합계 또는 점포성 행 수: {summary.get('store_count_total', 0):,}
- 선택 업종 점포 수: {summary.get('target_store_count', 0):,}
- 예정 업종 비중: {summary.get('competition_ratio', 0)}%
- 공공데이터 기반 평균 결제액 추정: {summary.get('avg_payment', 0):,}원
- 주말 비중 추정: {summary.get('weekend_ratio', 0)}%
- 피크 시간대 후보: {summary.get('peak_time')}

[데이터 기반 적합도 계산 결과]
- 최종 Brand-Space Fit Score: {score_result.get('final_score')}점
- 적합도 등급: {get_fit_label(score_result.get('final_score'))}
- 유동인구 점수: {score_result.get('traffic_score')}점
- 매출 규모 점수: {score_result.get('sales_score')}점
- 객단가 적합 점수: {score_result.get('price_score')}점
- 경쟁 강도 점수: {score_result.get('competition_score')}점
- 점포 밀도 점수: {score_result.get('density_score')}점

[주요 업종 분포 TOP]
{chr(10).join(category_lines)}

[주요 상권/행정동/주소 키워드 TOP]
{chr(10).join(area_lines)}

[분석에 사용된 주요 컬럼]
{chr(10).join(used_col_lines) if used_col_lines else '- 자동 탐색 가능한 핵심 수치 컬럼이 부족함'}
""".strip()


# =========================================================
# 5. Gemini / Hugging Face
# =========================================================

def extract_json(text: str) -> dict[str, Any]:
    if not text:
        raise ValueError("Gemini 응답이 비어 있습니다.")

    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```json", "", text)
        text = re.sub(r"^```", "", text)
        text = re.sub(r"```$", "", text)
        text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return json.loads(match.group(0))
        raise ValueError("Gemini 응답에서 JSON을 추출하지 못했습니다.")


def make_gemini_prompt(data_context: str) -> str:
    return f"""
너는 NEXT-SPOT의 AI 상권분석 엔진이다.
아래의 사용자 입력값과 로컬 CSV/Excel 공공데이터 요약을 근거로 상업용 부동산·창업 입지 분석을 수행하라.

중요 규칙:
- 제공된 데이터 요약에 없는 숫자를 새로 만들어내지 마라.
- 데이터가 0이거나 부족한 항목은 반드시 "데이터 확인 필요"라고 표시하라.
- Brand-Space Fit Score는 제공된 계산 결과를 그대로 사용하라.
- 경쟁 점포가 많은 것을 무조건 부정적으로 해석하지 마라. 수요 검증 신호와 차별화 부담을 분리해서 설명하라.
- 사용자가 입력한 업종을 중심으로 분석하되, 대안 업종도 제안하라.
- 반드시 JSON만 반환하라. JSON 밖에는 설명, 코드블록, 마크다운을 쓰지 마라.

{data_context}

아래 JSON 스키마를 정확히 지켜 한국어로 작성하라.

{{
  "summary": "전체 분석 한 줄 요약",
  "fit_score": 0,
  "fit_label": "매우 적합/적합/보통/주의 필요/부적합 가능성 높음 중 하나",
  "kpis": {{
    "foot_traffic": "공공데이터 기반 유동인구 요약 또는 데이터 확인 필요",
    "sales_total": "공공데이터 기반 매출 요약 또는 데이터 확인 필요",
    "average_payment": "공공데이터 기반 평균 결제액 또는 데이터 확인 필요",
    "competition": "업종 경쟁 강도 요약",
    "weekend_ratio": "주말 비중 또는 데이터 확인 필요",
    "peak_time": "피크 시간대 또는 데이터 확인 필요"
  }},
  "recommendations": [
    {{
      "name": "추천 업종명",
      "score": 0,
      "demand": "낮음/보통/높음/매우 높음 중 하나",
      "competition": "낮음/보통/높음 중 하나",
      "target": ["핵심 타깃1", "핵심 타깃2"],
      "pros": ["장점1", "장점2"],
      "cons": ["단점1", "단점2"],
      "strategy": "실행 전략"
    }},
    {{
      "name": "대안 업종명",
      "score": 0,
      "demand": "낮음/보통/높음/매우 높음 중 하나",
      "competition": "낮음/보통/높음 중 하나",
      "target": ["핵심 타깃1", "핵심 타깃2"],
      "pros": ["장점1"],
      "cons": ["단점1"],
      "strategy": "실행 전략"
    }}
  ],
  "concept": {{
    "selected_name": "공간 콘셉트명",
    "match": 0,
    "description": "공간 콘셉트 설명",
    "lighting": "조명 전략",
    "photo_zones": "포토존 전략",
    "palette": [
      {{"name": "색상명1", "hex": "#1E3A8A"}},
      {{"name": "색상명2", "hex": "#C5A880"}},
      {{"name": "색상명3", "hex": "#F8FAFC"}},
      {{"name": "색상명4", "hex": "#0F172A"}},
      {{"name": "색상명5", "hex": "#E2E8F0"}}
    ],
    "visual_prompt": "Photorealistic English prompt for commercial interior/exterior visualization"
  }},
  "report": {{
    "title": "리포트 제목",
    "executive_summary": "4~5문장 요약",
    "market_diagnosis": "상권 수요와 입지 특성 분석",
    "consumer_analysis": "타깃 고객 분석",
    "competition_analysis": "경쟁 환경 분석",
    "price_strategy": "가격 전략",
    "operation_strategy": "운영 전략",
    "branding_strategy": "브랜딩 전략",
    "risk_analysis": "리스크 및 보완점",
    "action_plan": ["1단계 실행 계획", "2단계 실행 계획", "3단계 실행 계획"],
    "score_rationale": ["점수 근거1", "점수 근거2", "점수 근거3"],
    "final_decision": "추천/조건부 추천/보류 중 하나와 근거",
    "limitations": "분석 한계와 추가 검증 필요 데이터"
  }}
}}
""".strip()


def validate_ai_json(data: dict[str, Any]) -> None:
    required = ["summary", "fit_score", "fit_label", "kpis", "recommendations", "concept", "report"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Gemini 응답 필수 항목 누락: {', '.join(missing)}")
    if not isinstance(data.get("recommendations"), list) or len(data["recommendations"]) == 0:
        raise ValueError("recommendations 항목이 비어 있습니다.")


def run_gemini_json(api_key: str, prompt: str, model_name: str) -> tuple[dict[str, Any], str]:
    if genai is None or types is None:
        raise RuntimeError("google-genai 라이브러리가 설치되지 않았습니다. `py -m pip install google-genai`를 실행하세요.")
    if not api_key:
        raise RuntimeError("Gemini API Key가 필요합니다.")

    client = genai.Client(api_key=api_key)
    candidates = list(dict.fromkeys([model_name, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]))
    last_error = None

    for model in candidates:
        if not model:
            continue
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.45,
                ),
            )
            parsed = extract_json(response.text)
            validate_ai_json(parsed)
            return parsed, model
        except Exception as err:
            last_error = err

    raise RuntimeError(f"Gemini 호출 실패: {last_error}")


def make_local_analysis(summary: dict[str, Any], score_result: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    final_score = score_result.get("final_score", 0)
    fit_label = get_fit_label(final_score)
    location = inputs.get("location", "분석 지역")
    business_type = inputs.get("business_type", "예정 업종")
    target = inputs.get("target_customer", "타깃 고객")
    mood = inputs.get("space_mood", "공간 분위기")

    return {
        "summary": f"{location}의 {business_type} 입지는 공공데이터 기준 {fit_label} 수준으로 판단된다.",
        "fit_score": final_score,
        "fit_label": fit_label,
        "kpis": {
            "foot_traffic": format_people(summary.get("estimated_foot_traffic_total", 0)),
            "sales_total": format_won(summary.get("estimated_sales_total", 0)),
            "average_payment": format_won(summary.get("avg_payment", 0)),
            "competition": f"관련 업종 {summary.get('target_store_count', 0):,}건, 비중 {summary.get('competition_ratio', 0)}%",
            "weekend_ratio": f"{summary.get('weekend_ratio', 0)}%" if summary.get("weekend_ratio", 0) else "데이터 확인 필요",
            "peak_time": summary.get("peak_time", "데이터 확인 필요"),
        },
        "recommendations": [
            {
                "name": business_type,
                "score": final_score,
                "demand": "데이터 기반 검토 필요" if summary.get("estimated_foot_traffic_total", 0) <= 0 else "보통 이상",
                "competition": "높음" if summary.get("competition_ratio", 0) >= 10 else "보통",
                "target": [target, "지역 방문객"],
                "pros": ["사용자 입력 업종과 직접 연결된다", "공공데이터 기반 점수 산정이 가능하다"],
                "cons": ["세부 카드매출·임대료 데이터는 추가 확인이 필요하다", "동일 업종 경쟁 점포의 질적 수준은 별도 조사가 필요하다"],
                "strategy": "데이터로 확인된 유동·경쟁 구조를 기준으로 가격, 메뉴, 공간 경험을 차별화해야 한다.",
            },
            {
                "name": f"{business_type} 기반 팝업/복합형 매장",
                "score": max(0, safe_float(final_score) - 5),
                "demand": "보통",
                "competition": "보통",
                "target": [target, "SNS 방문객"],
                "pros": ["초기 투자 리스크를 줄이며 콘셉트 검증이 가능하다"],
                "cons": ["장기 매출 안정성은 추가 검증이 필요하다"],
                "strategy": "초기에는 팝업형 운영으로 수요를 검증한 뒤 정식 매장화하는 방식이 적합하다.",
            },
        ],
        "concept": {
            "selected_name": f"{mood} 콘셉트",
            "match": min(100, safe_int(final_score) + 5),
            "description": f"{target}이 체감할 수 있는 {mood} 기반의 공간 경험을 설계한다.",
            "lighting": "입구는 밝게, 체류 구역은 따뜻한 간접조명 중심으로 구성한다.",
            "photo_zones": "간판, 대표 상품 진열대, 좌석 배경면을 촬영 포인트로 설계한다.",
            "palette": [
                {"name": "Deep Blue", "hex": "#1E3A8A"},
                {"name": "Warm Gold", "hex": "#C5A880"},
                {"name": "Soft White", "hex": "#F8FAFC"},
                {"name": "Charcoal", "hex": "#0F172A"},
                {"name": "Light Gray", "hex": "#E2E8F0"},
            ],
            "visual_prompt": make_image_prompt(inputs),
        },
        "report": {
            "title": f"{location} {business_type} 데이터 기반 상권분석 리포트",
            "executive_summary": "Gemini API를 사용하지 않았거나 호출에 실패해 로컬 공공데이터 계산 결과를 중심으로 분석했다. 점수는 유동인구, 매출 규모, 객단가 적합성, 경쟁 강도, 점포 밀도를 조합해 산정했다. 데이터가 0으로 표시된 항목은 원본 파일에 해당 컬럼이 없거나 자동 탐색이 어려운 경우다. 최종 창업 의사결정 전에는 임대료, 카드매출, 현장 경쟁점 조사가 추가되어야 한다.",
            "market_diagnosis": f"분석에 사용한 동일 분기 분석 레코드 수는 {summary.get('row_count', 0):,}행이다. 유동인구와 매출 컬럼이 확인된 경우 이를 수요 지표로 사용했고, 확인되지 않은 경우 데이터 확인 필요로 처리했다.",
            "consumer_analysis": f"주 타깃은 {target}이다. 데이터만으로 소비 동기를 단정하기 어렵기 때문에, 방문 목적과 시간대는 현장 관찰 또는 추가 설문으로 보완해야 한다.",
            "competition_analysis": f"선택 업종 점포 수는 {summary.get('target_store_count', 0):,}건이며 비중은 {summary.get('competition_ratio', 0)}%다. 경쟁이 높다면 수요 검증 신호와 차별화 부담이 동시에 존재한다.",
            "price_strategy": f"사용자 예상 평균 판매가는 {inputs.get('expected_price', 0):,}원이고, 데이터 기반 평균 결제액 추정은 {summary.get('avg_payment', 0):,}원이다. 차이가 크면 세트 구성, 객단가 단계화, 프리미엄 옵션 분리가 필요하다.",
            "operation_strategy": "초기에는 피크 시간대 후보와 주말 비중 데이터를 기준으로 영업시간과 인력 배치를 설계한다. 데이터가 부족한 경우 2주 단위 POS·방문객 카운팅으로 보정한다.",
            "branding_strategy": f"{mood}를 브랜드 메시지와 공간 경험으로 일관되게 연결해야 한다. 간판, 메뉴판, 대표 상품, 포토존의 시각 언어를 통일하는 것이 중요하다.",
            "risk_analysis": "유동인구·매출·점포 데이터를 같은 분기로 맞췄지만, 공공데이터의 집계 방식과 실제 매장 성과에는 차이가 있을 수 있다. 동일 기간·동일 상권 단위의 데이터인지 확인이 필요하다.",
            "action_plan": ["원본 데이터의 기준 연도와 분기를 확인한다", "동일 업종 경쟁점 10곳을 현장 조사한다", "2주간 예상 판매가와 방문 전환율을 검증한다"],
            "score_rationale": ["공식 핵심 컬럼(TOT_FLPOP_CO, THSMON_SELNG_AMT, THSMON_SELNG_CO, STOR_CO)만 사용해 점수화했다", "예상 판매가와 평균 결제액 추정의 차이를 반영했다", "관련 업종 비중을 경쟁 강도 지표로 사용했다"],
            "final_decision": "조건부 추천. 데이터가 충분히 매칭된 경우 입점 검토가 가능하지만, 세부 매출과 임대료 검증이 필요하다.",
            "limitations": "CSV/Excel 파일의 컬럼명이 표준화되어 있지 않으면 일부 수치가 자동 탐색되지 않을 수 있다. 카드매출, 임대료, 공실률, 현장 유동인구는 추가 데이터가 필요하다.",
        },
    }


def make_image_prompt(inputs: dict[str, Any]) -> str:
    return f"""
Photorealistic architectural visualization of a {inputs.get('business_type', 'commercial store')} in {inputs.get('location', 'Seoul')}, Korea.
The space is designed for {inputs.get('target_customer', 'local customers')}, with a {inputs.get('space_mood', 'premium retail')} atmosphere.
Show realistic Korean street context, storefront, clear Korean signage, pedestrian flow, interior lighting, product display, seating or service zone, and brand-consistent spatial design.
Commercial real estate marketing image, natural daylight, wide angle, highly realistic, 8k quality.
Avoid low resolution, blurry details, watermark, logo, extra text, distorted furniture, deformed people, unrealistic perspective.
""".strip()


def run_huggingface_image(api_key: str, prompt: str, model_name: str) -> tuple[str, str]:
    if InferenceClient is None:
        raise RuntimeError("huggingface_hub 라이브러리가 설치되지 않았습니다. `py -m pip install huggingface_hub Pillow`를 실행하세요.")
    if not api_key:
        raise RuntimeError("Hugging Face Access Token이 필요합니다.")

    model_name = model_name or "black-forest-labs/FLUX.1-schnell"
    client = InferenceClient(provider="auto", api_key=api_key, timeout=180)

    attempts = [
        {"prompt": prompt, "model": model_name, "width": 1024, "height": 768, "num_inference_steps": 28, "guidance_scale": 7.5},
        {"prompt": prompt, "model": model_name, "width": 1024, "height": 768},
        {"prompt": prompt, "model": model_name},
    ]

    last_error = None
    for kwargs in attempts:
        try:
            image = client.text_to_image(**kwargs)
            GENERATED_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
            save_path = GENERATED_IMAGE_DIR / f"next_spot_hf_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            image.save(save_path)
            return str(save_path), model_name
        except Exception as err:
            last_error = err

    raise RuntimeError(f"Hugging Face 이미지 생성 실패: {last_error}")


# =========================================================
# 6. 렌더링 함수
# =========================================================

def metric_card(label: str, value: Any, caption: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{e(label)}</div>
            <div class="metric-value">{e(value)}</div>
            <div class="metric-caption">{e(caption)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def progress_row(label: str, value: Any, suffix: str = "점") -> None:
    v = max(0, min(100, safe_int(value)))
    st.markdown(
        f"""
        <div style="margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between;">
                <b>{e(label)}</b><b>{v}{e(suffix)}</b>
            </div>
            <div class="bar-bg"><div class="bar-fill" style="width:{v}%;"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def dataframe_preview(df: pd.DataFrame, max_rows: int = 120) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    return df.head(max_rows)


# =========================================================
# 7. 사이드바
# =========================================================

with st.sidebar:
    st.markdown("<div class='brand-title'>NEXT-SPOT</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-subtitle'>Local Data · Gemini · HF Image</div>", unsafe_allow_html=True)

    st.header("기본 입력")
    location = st.text_input("분석 지역/상권 키워드", value=st.session_state.last_inputs.get("location", "성수"), help="예: 성수, 홍대, 연남, 강남역, 길동")
    selected_gu = st.selectbox("기준 자치구", options=SEOUL_GU_LIST, index=SEOUL_GU_LIST.index(st.session_state.last_inputs.get("selected_gu", "성동구")) if st.session_state.last_inputs.get("selected_gu", "성동구") in SEOUL_GU_LIST else SEOUL_GU_LIST.index("성동구"))
    market_type = st.selectbox("상권 유형", ["상업/관광지", "오피스", "주거지", "대학가", "복합 문화 상권", "역세권", "로컬 골목상권"], index=0)
    business_type = st.text_input("예정 업종", value=st.session_state.last_inputs.get("business_type", "디저트 카페"))
    target_customer = st.text_input("타깃 고객", value=st.session_state.last_inputs.get("target_customer", "20~30대 여성, SNS 방문객"))
    space_mood = st.text_input("공간 분위기", value=st.session_state.last_inputs.get("space_mood", "감각적이고 프리미엄한 디저트 바"))

    c1, c2 = st.columns(2)
    with c1:
        expected_price = st.number_input("예상 평균 판매가", min_value=0, max_value=500000, value=int(st.session_state.last_inputs.get("expected_price", 12000)), step=500)
    with c2:
        space_size = st.number_input("매장 면적", min_value=1, max_value=500, value=int(st.session_state.last_inputs.get("space_size", 18)), step=1)

    monthly_rent = st.number_input("예상 월 임대료", min_value=0, max_value=100000000, value=int(st.session_state.last_inputs.get("monthly_rent", 3500000)), step=100000)
    operation_goal = st.selectbox("운영 목표", ["초기 창업 리스크 감소", "브랜드 팝업 운영", "프랜차이즈 입점 검토", "로컬 브랜드 확장", "부동산 후보지 비교"], index=0)

    st.divider()
    st.caption("공공데이터와 AI 설정은 서버에서 안전하게 관리한다.")

    # 공개 사용자 화면에서는 파일 업로드, API 키 입력, 모델 선택을 제공하지 않는다.
    uploaded_files = None
    show_raw_data = False
    gemini_api_key = DEFAULT_GEMINI_KEY
    gemini_model = DEFAULT_GEMINI_MODEL
    use_gemini = True
    hf_token = DEFAULT_HF_TOKEN
    hf_model = DEFAULT_HF_MODEL


# =========================================================
# 8. 상단 바 / 초기 데이터 상태
# =========================================================

st.markdown(
    """
    <div class="topbar">
        <div class="topbar-left">NEXT-SPOT</div>
        <div class="topbar-right">공공데이터 파일 기반 상권분석 시스템</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='page-title'>NEXT-SPOT 데이터 기반 상권분석</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='page-subtitle'>지역·업종 입력값과 사전 등록된 공공데이터를 연결해 상권 적합도와 실행 전략을 분석한다.</div>",
    unsafe_allow_html=True,
)

with st.spinner("로컬 CSV/Excel 데이터를 탐색하는 중입니다..."):
    current_dataset = build_market_dataset(location, selected_gu, business_type, uploaded_files)
    current_summary = summarize_market_dataset(current_dataset, business_type, expected_price)
    current_score = calculate_fit_score(current_summary, expected_price)

mc1, mc2, mc3, mc4 = st.columns(4)
with mc1:
    metric_card("탐색된 데이터 파일", f"{current_summary.get('file_count', 0):,}개", "CSV/XLSX/XLS 자동 탐색")
with mc2:
    metric_card("분석 레코드", f"{current_summary.get('row_count', 0):,}행", current_summary.get("data_quarter_label", "기준 분기 확인 필요"))
with mc3:
    metric_card("현재 계산 점수", f"{current_score.get('final_score')}점", get_fit_label(current_score.get("final_score")))
with mc4:
    metric_card("선택 업종 객단가", format_won(current_summary.get("avg_payment", 0)), current_summary.get("data_quarter_label", "동일 분기 기준"))

left_intro, right_intro = st.columns([1.5, 1])
with left_intro:
    st.markdown("<div class='section-title'>분석 흐름</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="soft-card">
        <b>1. 파일 자동 탐색</b><br>
        현재 프로젝트 폴더와 <code>data</code> 하위 폴더의 CSV/Excel 파일을 읽는다.<br><br>
        <b>2. 지역·업종 필터링</b><br>
        사용자가 입력한 지역명, 자치구, 예정 업종을 기준으로 관련 행을 추출한다.<br><br>
        <b>3. 데이터 기반 점수 계산</b><br>
        유동인구, 매출, 결제 건수, 점포 수, 업종 비중을 기준으로 Brand-Space Fit Score를 계산한다.<br><br>
        <b>4. Gemini 분석</b><br>
        계산된 데이터 요약을 Gemini 프롬프트에 삽입해 상권 리포트와 콘셉트 전략을 생성한다.
        </div>
        """,
        unsafe_allow_html=True,
    )
with right_intro:
    st.markdown("<div class='section-title'>현재 데이터 상태</div>", unsafe_allow_html=True)
    if current_summary.get("file_count", 0) > 0:
        matched_sources = current_summary.get("matched_file_count", 0)
        matched_rows = current_summary.get("row_count", 0)
        st.markdown(
            f"<div class='soft-card'><b>공공데이터 연결 완료</b><br>"
            f"<span class='small-muted'>지역 매칭 데이터 소스 {matched_sources:,}개 · 분석 가능 행 {matched_rows:,}행</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<div class='red-box'>분석 데이터가 준비되지 않았다. 관리자 확인이 필요하다.</div>", unsafe_allow_html=True)

if current_dataset.get("errors"):
    st.warning("일부 데이터 소스를 불러오지 못했다. 관리자 확인이 필요하다.")

st.divider()

analyze_button = st.button("NEXT-SPOT 데이터 기반 AI 분석 실행", type="primary", use_container_width=True)


# =========================================================
# 9. 분석 실행
# =========================================================

if analyze_button:
    if not location.strip():
        st.error("분석 지역/상권 키워드를 입력해야 한다.")
        st.stop()
    if not business_type.strip():
        st.error("예정 업종을 입력해야 한다.")
        st.stop()
    if current_summary.get("file_count", 0) <= 0:
        st.error("분석할 CSV/Excel 데이터 파일을 찾지 못했다. 현재 폴더 또는 data 폴더에 파일을 넣어야 한다.")
        st.stop()
    if current_summary.get("matched_file_count", 0) <= 0 or current_summary.get("row_count", 0) <= 0:
        st.error("입력한 지역과 정확히 연결되는 공공데이터가 없어 분석을 중단했다. 지역명을 다시 확인해야 한다.")
        st.stop()

    inputs = {
        "location": location,
        "selected_gu": selected_gu,
        "market_type": market_type,
        "business_type": business_type,
        "target_customer": target_customer,
        "space_mood": space_mood,
        "expected_price": expected_price,
        "monthly_rent": monthly_rent,
        "space_size": space_size,
        "operation_goal": operation_goal,
    }
    st.session_state.last_inputs = inputs

    data_context = make_data_context(current_dataset, current_summary, current_score, inputs)
    prompt = make_gemini_prompt(data_context)

    ai_data = None
    used_model = "Local data calculation"
    gemini_error = None

    if use_gemini:
        if not gemini_api_key:
            gemini_error = "Gemini API Key가 없어 로컬 데이터 기반 분석으로 대체했다."
        else:
            with st.spinner("Gemini가 공공데이터 요약을 기반으로 상권분석 리포트를 생성하는 중입니다..."):
                try:
                    ai_data, used_model = run_gemini_json(gemini_api_key, prompt, gemini_model)
                except Exception as err:
                    gemini_error = str(err)

    if ai_data is None:
        ai_data = make_local_analysis(current_summary, current_score, inputs)

    # Gemini가 임의 점수로 바꾸지 못하도록 앱 계산 점수를 우선 적용한다.
    ai_data["fit_score"] = current_score.get("final_score")
    ai_data["fit_label"] = get_fit_label(current_score.get("final_score"))
    ai_data["_meta"] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_used": used_model,
        "gemini_error": gemini_error,
        "summary": current_summary,
        "score_result": current_score,
        "source_count": current_summary.get("matched_file_count", 0),
    }

    st.session_state.analysis = ai_data
    st.session_state.model_used = used_model
    if gemini_error:
        st.warning(f"Gemini 분석 대신 로컬 데이터 계산 결과를 표시한다. 사유: {gemini_error}")
    else:
        st.success(f"분석 완료: {used_model}")


# =========================================================
# 10. 결과 화면
# =========================================================

if st.session_state.analysis is None:
    st.markdown(
        """
        <div class="gray-box">
        분석 버튼을 누르면 결과 대시보드가 생성된다. 이 버전은 <b>next_spot_integrated_app.py</b>를 사용하지 않고,
        현재 프로젝트 폴더의 CSV/Excel 파일을 직접 읽어 분석한다.
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    data = st.session_state.analysis
    meta = data.get("_meta", {})
    summary = meta.get("summary", current_summary)
    score_result = meta.get("score_result", current_score)
    report = data.get("report", {})
    concept = data.get("concept", {})

    st.markdown("<div class='section-title'>분석 결과 대시보드</div>", unsafe_allow_html=True)

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        metric_card("Brand-Space Fit Score", f"{data.get('fit_score')}점", data.get("fit_label"))
    with r2:
        metric_card("추정 유동인구", format_people(summary.get("estimated_foot_traffic_total", 0)), summary.get("data_quarter_label", "동일 분기 기준"))
    with r3:
        metric_card("선택 업종 추정 매출", format_won(summary.get("estimated_sales_total", 0)), summary.get("data_quarter_label", "동일 분기 기준"))
    with r4:
        metric_card("선택 업종 객단가", format_won(summary.get("avg_payment", 0)), "매출액 ÷ 결제 건수")

    r5, r6, r7, r8 = st.columns(4)
    with r5:
        metric_card("분석 레코드", f"{summary.get('row_count', 0):,}행", summary.get("data_quarter_label", "동일 분기 기준"))
    with r6:
        metric_card("전체 점포 수", format_count(summary.get("store_count_total", 0), "개"), "STOR_CO 합계")
    with r7:
        metric_card("선택 업종 점포", format_count(summary.get("target_store_count", 0), "개"), f"전체 점포 중 {summary.get('competition_ratio', 0)}%")
    with r8:
        metric_card("피크 시간대", summary.get("peak_time", "데이터 확인 필요"), "유동인구 시간대별 합계")

    tab_report, tab_data, tab_score, tab_concept, tab_export = st.tabs([
        "AI 분석 리포트", "공공데이터 근거", "점수 계산", "공간 콘셉트·이미지", "리포트 내보내기"
    ])

    with tab_report:
        st.markdown(f"### {e(report.get('title', 'NEXT-SPOT 상권분석 리포트'))}")
        st.markdown(f"<div class='notice-box'><b>요약</b><br>{e(data.get('summary'))}</div>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        sections = [
            ("Executive Summary", report.get("executive_summary")),
            ("상권 진단", report.get("market_diagnosis")),
            ("소비자 분석", report.get("consumer_analysis")),
            ("경쟁 환경 분석", report.get("competition_analysis")),
            ("가격 전략", report.get("price_strategy")),
            ("운영 전략", report.get("operation_strategy")),
            ("브랜딩 전략", report.get("branding_strategy")),
            ("리스크 분석", report.get("risk_analysis")),
        ]
        for title, body in sections:
            st.markdown(f"#### {title}")
            st.write(body or "확인이 필요하다.")

        st.markdown("#### 실행 계획")
        for item in report.get("action_plan", []):
            st.write(f"- {item}")

        st.markdown(f"<div class='green-box'><b>최종 판단</b><br>{e(report.get('final_decision', '확인이 필요하다.'))}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='gray-box'><b>분석 한계</b><br>{e(report.get('limitations', '추가 검증이 필요하다.'))}</div>", unsafe_allow_html=True)

    with tab_data:
        st.markdown("### 공공데이터 요약")
        evidence_df = pd.DataFrame([
            {"항목": "탐색된 데이터 파일", "값": f"{summary.get('file_count', 0):,}개"},
            {"항목": "분석 기준 분기", "값": summary.get("data_quarter_label", "확인 필요")},
            {"항목": "분석 레코드", "값": f"{summary.get('row_count', 0):,}행"},
            {"항목": "원본 전체 행", "값": f"{summary.get('raw_row_count', 0):,}행"},
            {"항목": "추정 유동인구", "값": format_people(summary.get("estimated_foot_traffic_total", 0))},
            {"항목": "선택 업종 추정 매출", "값": format_won(summary.get("estimated_sales_total", 0))},
            {"항목": "전체 상권 추정 매출", "값": format_won(summary.get("market_sales_total", 0))},
            {"항목": "추정 결제/매출 건수", "값": format_count(summary.get("estimated_sales_count", 0), "건")},
            {"항목": "전체 점포 수", "값": format_count(summary.get("store_count_total", 0), "개")},
            {"항목": "선택 업종 점포 수", "값": format_count(summary.get("target_store_count", 0), "개")},
            {"항목": "선택 업종 점포 비중", "값": f"{summary.get('competition_ratio', 0)}%"},
            {"항목": "데이터 신뢰도", "값": f"{summary.get('data_confidence_score', 0)}점"},
            {"항목": "주말 비중", "값": f"{summary.get('weekend_ratio', 0)}%" if summary.get("weekend_ratio", 0) else "데이터 확인 필요"},
        ])
        st.dataframe(evidence_df, use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### 주요 업종 분포 TOP 10")
            top_categories = summary.get("top_categories", {})
            if top_categories:
                st.dataframe(pd.DataFrame(list(top_categories.items()), columns=["업종/분류", "점포 수"]), use_container_width=True, hide_index=True)
            else:
                st.info("업종 분포 컬럼을 찾지 못했다.")
        with col_b:
            st.markdown("#### 주요 상권/지역 키워드 TOP 10")
            top_areas = summary.get("top_areas", {})
            if top_areas:
                st.dataframe(pd.DataFrame(list(top_areas.items()), columns=["상권/지역", "유동인구"]), use_container_width=True, hide_index=True)
            else:
                st.info("상권명 또는 주소 컬럼을 찾지 못했다.")

        st.caption("내부 파일명, 서버 경로, 원본 데이터는 공개 화면에 표시하지 않는다.")

    with tab_score:
        st.markdown("### Brand-Space Fit Score 계산 근거")
        score_df = pd.DataFrame([
            {"구성 요소": "유동인구 점수", "점수": score_result.get("traffic_score"), "반영 비중": "25%", "의미": "지역 내 유동인구 규모"},
            {"구성 요소": "매출 규모 점수", "점수": score_result.get("sales_score"), "반영 비중": "25%", "의미": "공공데이터상 추정 매출 규모"},
            {"구성 요소": "객단가 적합 점수", "점수": score_result.get("price_score"), "반영 비중": "15%", "의미": "예상 판매가와 평균 결제액 차이"},
            {"구성 요소": "경쟁 강도 점수", "점수": score_result.get("competition_score"), "반영 비중": "25%", "의미": "관련 업종 수와 비중"},
            {"구성 요소": "점포 밀도 점수", "점수": score_result.get("density_score"), "반영 비중": "10%", "의미": "상권 내 점포 밀집도"},
        ])
        st.dataframe(score_df, use_container_width=True, hide_index=True)
        for _, row in score_df.iterrows():
            progress_row(row["구성 요소"], row["점수"])

        rationale = report.get("score_rationale", [])
        if rationale:
            st.markdown("#### AI 점수 해석 근거")
            for item in rationale:
                st.write(f"- {item}")

    with tab_concept:
        st.markdown("### 공간 콘셉트")
        c_left, c_right = st.columns([1.4, 1])
        with c_left:
            palette_html = "<div style='display:flex; overflow:hidden; border-radius:12px; border:1px solid #e5e7eb;'>"
            for p in concept.get("palette", []):
                hex_code = p.get("hex", "#E2E8F0")
                text_color = "#ffffff" if str(hex_code).upper() in ["#1E3A8A", "#0F172A", "#111827"] else "#111827"
                palette_html += f"<div style='flex:1; padding:18px; background:{e(hex_code)}; color:{text_color}; font-weight:800;'>{e(p.get('name'))}<br><span style='font-weight:500;'>{e(hex_code)}</span></div>"
            palette_html += "</div>"
            st.markdown(
                f"""
                <div class='soft-card'>
                    <span class='score-badge'>MATCH {e(concept.get('match', '확인 필요'))}%</span>
                    <h3>{e(concept.get('selected_name', '공간 콘셉트 확인 필요'))}</h3>
                    <p style='line-height:1.8; color:#334155;'>{e(concept.get('description', '확인이 필요하다.'))}</p>
                    {palette_html}
                    <br>
                    <div class='notice-box'><b>조명</b><br>{e(concept.get('lighting', '확인이 필요하다.'))}</div><br>
                    <div class='notice-box'><b>포토존</b><br>{e(concept.get('photo_zones', '확인이 필요하다.'))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            image_prompt = concept.get("visual_prompt") or make_image_prompt(st.session_state.last_inputs)
            st.caption("선택한 콘셉트와 타깃 정보를 기반으로 공간 시뮬레이션을 생성한다.")
        with c_right:
            st.markdown("#### Hugging Face 이미지 생성")
            if st.button("공간 시뮬레이션 이미지 생성", key="hf_image_run"):
                with st.spinner("Hugging Face 이미지 생성 중입니다..."):
                    try:
                        image_path, image_model = run_huggingface_image(hf_token, image_prompt, hf_model)
                        st.session_state.hf_image_path = image_path
                        st.session_state.hf_image_prompt = image_prompt
                        st.session_state.hf_image_model_used = image_model
                        st.success(f"이미지 생성 완료: {image_model}")
                    except Exception as err:
                        st.error(f"이미지 생성 실패: {err}")

            if st.session_state.hf_image_path:
                st.image(st.session_state.hf_image_path, caption=f"Generated by Hugging Face · {st.session_state.hf_image_model_used}", use_container_width=True)
                try:
                    image_bytes = Path(st.session_state.hf_image_path).read_bytes()
                    st.download_button("생성 이미지 다운로드", data=image_bytes, file_name=Path(st.session_state.hf_image_path).name, mime="image/png", use_container_width=True)
                except Exception:
                    st.warning("이미지 파일을 읽지 못했다.")
            else:
                st.markdown("<div class='gray-box'>아직 생성된 이미지가 없다. Hugging Face 토큰을 입력한 뒤 버튼을 누르면 된다.</div>", unsafe_allow_html=True)

    with tab_export:
        st.markdown("### 분석 결과 내보내기")

        public_export = {k: v for k, v in data.items() if k != "_meta"}
        public_export["meta"] = {
            "generated_at": meta.get("generated_at"),
            "model_used": meta.get("model_used"),
            "matched_source_count": meta.get("source_count", 0),
        }
        export_json = json.dumps(public_export, ensure_ascii=False, indent=2, default=str)
        report_text = f"""
# {report.get('title', 'NEXT-SPOT 상권분석 리포트')}

생성 시각: {meta.get('generated_at')}

## 요약
{data.get('summary')}

## Executive Summary
{report.get('executive_summary', '')}

## 상권 진단
{report.get('market_diagnosis', '')}

## 소비자 분석
{report.get('consumer_analysis', '')}

## 경쟁 환경 분석
{report.get('competition_analysis', '')}

## 가격 전략
{report.get('price_strategy', '')}

## 운영 전략
{report.get('operation_strategy', '')}

## 브랜딩 전략
{report.get('branding_strategy', '')}

## 리스크 분석
{report.get('risk_analysis', '')}

## 최종 판단
{report.get('final_decision', '')}

## 분석 한계
{report.get('limitations', '')}
""".strip()

        d1, d2 = st.columns(2)
        with d1:
            st.download_button("분석 JSON 다운로드", data=export_json, file_name="next_spot_analysis.json", mime="application/json", use_container_width=True)
        with d2:
            st.download_button("리포트 Markdown 다운로드", data=report_text, file_name="next_spot_report.md", mime="text/markdown", use_container_width=True)


st.divider()
st.caption("NEXT-SPOT Secure MVP | Public Data · AI Market Analysis")
