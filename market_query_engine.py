from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import duckdb
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PARQUET_DIR = BASE_DIR / "data" / "parquet"
MANIFEST_PATH = PARQUET_DIR / "manifest.json"

PARQUET_FILES = {
    "foot_traffic": PARQUET_DIR / "foot_traffic.parquet",
    "sales": PARQUET_DIR / "sales.parquet",
    "stores": PARQUET_DIR / "stores.parquet",
}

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

LOCATION_COLUMN_CANDIDATES = [
    "TRDAR_CD_NM", "ADSTRD_CD_NM", "SIGNGU_CD_NM", "CTY_NM", "ROAD_NM", "ADDRESS"
]


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").strip().lower())


def expand_location_keywords(location: str) -> list[str]:
    value = str(location or "").strip()
    if not value:
        return []

    terms = [value]
    for suffix in ["동", "역", "구", "로", "길"]:
        if value.endswith(suffix) and len(value) > len(suffix):
            terms.append(value[: -len(suffix)])

    return list(dict.fromkeys(normalize_text(term) for term in terms if term))


def expand_business_terms(business_type: str) -> list[str]:
    raw_terms = [
        normalize_text(term)
        for term in re.split(r"[,/·\s]+", str(business_type or ""))
        if term.strip()
    ]
    full = normalize_text(business_type)
    if full:
        raw_terms.append(full)

    expanded: list[str] = []
    for term in raw_terms:
        if len(term) >= 2:
            expanded.append(term)
        for alias_key, aliases in BUSINESS_CATEGORY_ALIASES.items():
            key = normalize_text(alias_key)
            if key in term or term in key:
                expanded.extend(normalize_text(alias) for alias in aliases)

    return list(dict.fromkeys(term for term in expanded if len(term) >= 2))


def sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''").replace("\\", "/")


def parquet_ref(path: Path) -> str:
    return f"read_parquet('{sql_path(path)}')"


def get_columns(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    if not path.exists():
        return []
    return [
        str(row[0])
        for row in con.execute(f"DESCRIBE SELECT * FROM {parquet_ref(path)}").fetchall()
    ]


def build_contains_clause(columns: Iterable[str], keywords: Iterable[str]) -> tuple[str, list[str]]:
    clauses: list[str] = []
    parameters: list[str] = []
    for column in columns:
        safe_column = '"' + str(column).replace('"', '""') + '"'
        for keyword in keywords:
            clauses.append(f"REPLACE(LOWER(CAST({safe_column} AS VARCHAR)), ' ', '') LIKE ?")
            parameters.append(f"%{normalize_text(keyword)}%")
    if not clauses:
        return "FALSE", []
    return "(" + " OR ".join(clauses) + ")", parameters


def scalar(con: duckdb.DuckDBPyConnection, query: str, params: list[Any] | None = None, default: float = 0.0) -> float:
    row = con.execute(query, params or []).fetchone()
    if not row or row[0] is None:
        return default
    try:
        return float(row[0])
    except (TypeError, ValueError):
        return default


def rows_to_dict(rows: list[tuple[Any, Any]]) -> dict[str, int]:
    return {
        str(name): int(round(float(value or 0)))
        for name, value in rows
        if name is not None
    }


def quarter_label(quarter_code: int | None) -> str:
    if not quarter_code:
        return "기준 분기 확인 필요"
    text = str(int(quarter_code))
    return f"{text[:4]}년 {text[4]}분기" if len(text) == 5 else text


def latest_common_quarter(
    con: duckdb.DuckDBPyConnection,
    role_filters: dict[str, tuple[str, list[Any]]],
) -> int | None:
    quarter_sets: list[set[int]] = []
    for role, path in PARQUET_FILES.items():
        if not path.exists():
            continue
        columns = get_columns(con, path)
        if "STDR_YYQU_CD" not in columns:
            continue
        where_sql, params = role_filters[role]
        rows = con.execute(
            f"SELECT DISTINCT TRY_CAST(STDR_YYQU_CD AS BIGINT) FROM {parquet_ref(path)} WHERE {where_sql} AND STDR_YYQU_CD IS NOT NULL",
            params,
        ).fetchall()
        values = {int(row[0]) for row in rows if row[0] is not None}
        if values:
            quarter_sets.append(values)

    if not quarter_sets:
        return None
    common = set.intersection(*quarter_sets) if len(quarter_sets) > 1 else quarter_sets[0]
    if common:
        return max(common)
    return min(max(values) for values in quarter_sets)


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_market_dataset(
    location: str,
    selected_gu: str,
    business_type: str,
    manual_uploads: list[Any] | None = None,
) -> dict[str, Any]:
    del manual_uploads  # 공개 서비스에서는 사용하지 않는다.

    errors: list[str] = []
    files: list[dict[str, Any]] = []
    keywords = expand_location_keywords(location)

    con = duckdb.connect(database=":memory:")
    role_filters: dict[str, tuple[str, list[Any]]] = {}

    for role, path in PARQUET_FILES.items():
        if not path.exists():
            errors.append(f"{role} Parquet 파일 없음")
            role_filters[role] = ("FALSE", [])
            continue

        columns = get_columns(con, path)
        location_columns = [column for column in LOCATION_COLUMN_CANDIDATES if column in columns]
        where_sql, params = build_contains_clause(location_columns, keywords)
        role_filters[role] = (where_sql, params)

        total_rows = int(scalar(con, f"SELECT COUNT(*) FROM {parquet_ref(path)}"))
        matched_rows = int(scalar(con, f"SELECT COUNT(*) FROM {parquet_ref(path)} WHERE {where_sql}", params))

        business_rows = 0
        if role in {"sales", "stores"} and "SVC_INDUTY_CD_NM" in columns:
            business_clause, business_params = build_contains_clause(
                ["SVC_INDUTY_CD_NM"], expand_business_terms(business_type)
            )
            business_rows = int(
                scalar(
                    con,
                    f"SELECT COUNT(*) FROM {parquet_ref(path)} WHERE {where_sql} AND {business_clause}",
                    params + business_params,
                )
            )

        files.append({
            "file_name": path.name,
            "role": role,
            "rows": total_rows,
            "matched_rows": matched_rows,
            "business_rows": business_rows,
        })

    return {
        "files": files,
        "errors": errors,
        "keywords": keywords,
        "location": location,
        "selected_gu": selected_gu,
        "business_type": business_type,
        "role_filters": role_filters,
        "manifest": load_manifest(),
    }


def summarize_market_dataset(
    dataset: dict[str, Any],
    business_type: str,
    expected_price: int,
) -> dict[str, Any]:
    con = duckdb.connect(database=":memory:")
    role_filters: dict[str, tuple[str, list[Any]]] = dataset.get("role_filters", {})
    quarter_code = latest_common_quarter(con, role_filters)

    role_counts: dict[str, int] = {}
    raw_counts: dict[str, int] = {}
    for role, path in PARQUET_FILES.items():
        if not path.exists():
            role_counts[role] = 0
            raw_counts[role] = 0
            continue
        where_sql, params = role_filters.get(role, ("FALSE", []))
        quarter_condition = " AND TRY_CAST(STDR_YYQU_CD AS BIGINT) = ?" if quarter_code else ""
        role_counts[role] = int(
            scalar(
                con,
                f"SELECT COUNT(*) FROM {parquet_ref(path)} WHERE {where_sql}{quarter_condition}",
                params + ([quarter_code] if quarter_code else []),
            )
        )
        raw_counts[role] = int(scalar(con, f"SELECT COUNT(*) FROM {parquet_ref(path)}"))

    business_terms = expand_business_terms(business_type)
    business_clause, business_params = build_contains_clause(["SVC_INDUTY_CD_NM"], business_terms)

    # 유동인구 집계
    foot_path = PARQUET_FILES["foot_traffic"]
    foot_where, foot_params = role_filters.get("foot_traffic", ("FALSE", []))
    foot_q = " AND TRY_CAST(STDR_YYQU_CD AS BIGINT) = ?" if quarter_code else ""
    foot_all_params = foot_params + ([quarter_code] if quarter_code else [])

    foot_columns = set(get_columns(con, foot_path)) if foot_path.exists() else set()
    sum_expr = lambda column: f"COALESCE(SUM(TRY_CAST(\"{column}\" AS DOUBLE)), 0)" if column in foot_columns else "0"

    foot_selects = {
        "foot_total": sum_expr("TOT_FLPOP_CO"),
        "male": sum_expr("ML_FLPOP_CO"),
        "female": sum_expr("FML_FLPOP_CO"),
        "age10": sum_expr("AGRDE_10_FLPOP_CO"),
        "age20": sum_expr("AGRDE_20_FLPOP_CO"),
        "age30": sum_expr("AGRDE_30_FLPOP_CO"),
        "age40": sum_expr("AGRDE_40_FLPOP_CO"),
        "age50": sum_expr("AGRDE_50_FLPOP_CO"),
        "age60": sum_expr("AGRDE_60_ABOVE_FLPOP_CO"),
        "mon": sum_expr("MON_FLPOP_CO"), "tue": sum_expr("TUES_FLPOP_CO"),
        "wed": sum_expr("WED_FLPOP_CO"), "thu": sum_expr("THUR_FLPOP_CO"),
        "fri": sum_expr("FRI_FLPOP_CO"), "sat": sum_expr("SAT_FLPOP_CO"),
        "sun": sum_expr("SUN_FLPOP_CO"),
        "t0006": sum_expr("TMZON_00_06_FLPOP_CO"), "t0611": sum_expr("TMZON_06_11_FLPOP_CO"),
        "t1114": sum_expr("TMZON_11_14_FLPOP_CO"), "t1417": sum_expr("TMZON_14_17_FLPOP_CO"),
        "t1721": sum_expr("TMZON_17_21_FLPOP_CO"), "t2124": sum_expr("TMZON_21_24_FLPOP_CO"),
    }
    foot_values = {key: 0.0 for key in foot_selects}
    if foot_path.exists():
        aliases = ", ".join(f"{expr} AS {key}" for key, expr in foot_selects.items())
        row = con.execute(
            f"SELECT {aliases} FROM {parquet_ref(foot_path)} WHERE {foot_where}{foot_q}",
            foot_all_params,
        ).fetchone()
        if row:
            foot_values = {key: float(value or 0) for key, value in zip(foot_selects, row)}

    time_sums = {
        "00~06시": foot_values["t0006"], "06~11시": foot_values["t0611"],
        "11~14시": foot_values["t1114"], "14~17시": foot_values["t1417"],
        "17~21시": foot_values["t1721"], "21~24시": foot_values["t2124"],
    }
    peak_time = max(time_sums, key=time_sums.get) if time_sums and max(time_sums.values()) > 0 else "데이터 확인 필요"
    weekday_total = sum(foot_values[key] for key in ["mon", "tue", "wed", "thu", "fri", "sat", "sun"])
    weekend_ratio = round((foot_values["sat"] + foot_values["sun"]) / weekday_total * 100, 1) if weekday_total else 0

    gender_total = foot_values["male"] + foot_values["female"]
    ages = {
        "10대": foot_values["age10"], "20대": foot_values["age20"], "30대": foot_values["age30"],
        "40대 이상": foot_values["age40"] + foot_values["age50"] + foot_values["age60"],
    }
    age_total = sum(ages.values())
    demographics = {
        "age": {key: round(value / age_total * 100) for key, value in ages.items()} if age_total else {key: 0 for key in ages},
        "female": round(foot_values["female"] / gender_total * 100) if gender_total else 0,
        "male": round(foot_values["male"] / gender_total * 100) if gender_total else 0,
    }

    # 매출 집계
    sales_path = PARQUET_FILES["sales"]
    sales_where, sales_params = role_filters.get("sales", ("FALSE", []))
    sales_q = " AND TRY_CAST(STDR_YYQU_CD AS BIGINT) = ?" if quarter_code else ""
    sales_base_params = sales_params + ([quarter_code] if quarter_code else [])
    target_sales_total = target_sales_count = market_sales_total = market_sales_count = 0.0
    target_sales_rows = 0
    if sales_path.exists():
        sales_ref = parquet_ref(sales_path)
        market_sales_total = scalar(con, f"SELECT COALESCE(SUM(TRY_CAST(THSMON_SELNG_AMT AS DOUBLE)),0) FROM {sales_ref} WHERE {sales_where}{sales_q}", sales_base_params)
        market_sales_count = scalar(con, f"SELECT COALESCE(SUM(TRY_CAST(THSMON_SELNG_CO AS DOUBLE)),0) FROM {sales_ref} WHERE {sales_where}{sales_q}", sales_base_params)
        target_params = sales_base_params + business_params
        target_sales_total = scalar(con, f"SELECT COALESCE(SUM(TRY_CAST(THSMON_SELNG_AMT AS DOUBLE)),0) FROM {sales_ref} WHERE {sales_where}{sales_q} AND {business_clause}", target_params)
        target_sales_count = scalar(con, f"SELECT COALESCE(SUM(TRY_CAST(THSMON_SELNG_CO AS DOUBLE)),0) FROM {sales_ref} WHERE {sales_where}{sales_q} AND {business_clause}", target_params)
        target_sales_rows = int(scalar(con, f"SELECT COUNT(*) FROM {sales_ref} WHERE {sales_where}{sales_q} AND {business_clause}", target_params))

    # 점포 집계
    stores_path = PARQUET_FILES["stores"]
    stores_where, stores_params = role_filters.get("stores", ("FALSE", []))
    stores_q = " AND TRY_CAST(STDR_YYQU_CD AS BIGINT) = ?" if quarter_code else ""
    stores_base_params = stores_params + ([quarter_code] if quarter_code else [])
    store_count_total = target_store_count = 0.0
    target_store_rows = 0
    top_categories: dict[str, int] = {}
    if stores_path.exists():
        stores_ref = parquet_ref(stores_path)
        store_count_total = scalar(con, f"SELECT COALESCE(SUM(TRY_CAST(STOR_CO AS DOUBLE)),0) FROM {stores_ref} WHERE {stores_where}{stores_q}", stores_base_params)
        target_params = stores_base_params + business_params
        target_store_count = scalar(con, f"SELECT COALESCE(SUM(TRY_CAST(STOR_CO AS DOUBLE)),0) FROM {stores_ref} WHERE {stores_where}{stores_q} AND {business_clause}", target_params)
        target_store_rows = int(scalar(con, f"SELECT COUNT(*) FROM {stores_ref} WHERE {stores_where}{stores_q} AND {business_clause}", target_params))
        top_categories = rows_to_dict(con.execute(
            f"SELECT SVC_INDUTY_CD_NM, SUM(TRY_CAST(STOR_CO AS DOUBLE)) AS value FROM {stores_ref} WHERE {stores_where}{stores_q} GROUP BY 1 ORDER BY value DESC NULLS LAST LIMIT 10",
            stores_base_params,
        ).fetchall())

    top_areas: dict[str, int] = {}
    if foot_path.exists() and "TRDAR_CD_NM" in foot_columns:
        top_areas = rows_to_dict(con.execute(
            f"SELECT TRDAR_CD_NM, SUM(TRY_CAST(TOT_FLPOP_CO AS DOUBLE)) AS value FROM {parquet_ref(foot_path)} WHERE {foot_where}{foot_q} GROUP BY 1 ORDER BY value DESC NULLS LAST LIMIT 10",
            foot_all_params,
        ).fetchall())

    avg_payment = int(target_sales_total / target_sales_count) if target_sales_total > 0 and target_sales_count > 0 else 0
    competition_ratio = round(target_store_count / store_count_total * 100, 2) if store_count_total > 0 else 0

    required_checks = {
        "유동인구": foot_values["foot_total"] > 0,
        "선택 업종 매출": target_sales_total > 0,
        "선택 업종 결제 건수": target_sales_count > 0,
        "전체 점포 수": store_count_total > 0,
        "선택 업종 점포 수": target_store_count > 0,
        "공통 기준 분기": quarter_code is not None,
    }
    confidence = round(sum(required_checks.values()) / len(required_checks) * 100)

    file_entries = dataset.get("files", [])
    return {
        "row_count": sum(role_counts.values()),
        "raw_row_count": sum(raw_counts.values()),
        "file_count": sum(1 for path in PARQUET_FILES.values() if path.exists()),
        "matched_file_count": sum(1 for entry in file_entries if entry.get("matched_rows", 0) > 0),
        "data_quarter": quarter_code,
        "data_quarter_label": quarter_label(quarter_code),
        "data_confidence_score": confidence,
        "data_checks": required_checks,
        "estimated_foot_traffic_total": int(round(foot_values["foot_total"])),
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
        "target_categories": business_terms,
        "used_columns": {
            "foot_traffic": ["TOT_FLPOP_CO"],
            "sales_amount": ["THSMON_SELNG_AMT"],
            "sales_count": ["THSMON_SELNG_CO"],
            "store_count": ["STOR_CO"],
            "weekend": ["SAT_FLPOP_CO", "SUN_FLPOP_CO"],
        },
        "time_sums": dict(sorted(time_sums.items(), key=lambda item: item[1], reverse=True)),
        "source_row_counts": {
            "foot_traffic": role_counts.get("foot_traffic", 0),
            "sales": role_counts.get("sales", 0),
            "stores": role_counts.get("stores", 0),
            "target_sales": target_sales_rows,
            "target_stores": target_store_rows,
        },
        "engine": "DuckDB + Parquet",
    }
