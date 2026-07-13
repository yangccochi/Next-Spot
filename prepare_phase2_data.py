from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import duckdb


BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "data" / "public"
PARQUET_DIR = BASE_DIR / "data" / "parquet"
MANIFEST_PATH = PARQUET_DIR / "manifest.json"

SOURCES = {
    "foot_traffic": CSV_DIR / "foot_traffic.csv",
    "sales": CSV_DIR / "sales.csv",
    "stores": CSV_DIR / "stores.csv",
}

OUTPUTS = {
    role: PARQUET_DIR / f"{role}.parquet"
    for role in SOURCES
}

# 서비스 분석에 필요한 컬럼만 남긴다. 원본에 없는 컬럼은 자동 제외한다.
KEEP_COLUMNS = {
    "foot_traffic": [
        "STDR_YYQU_CD", "TRDAR_SE_CD", "TRDAR_SE_CD_NM", "TRDAR_CD", "TRDAR_CD_NM",
        "SIGNGU_CD", "SIGNGU_CD_NM", "ADSTRD_CD", "ADSTRD_CD_NM",
        "TOT_FLPOP_CO", "ML_FLPOP_CO", "FML_FLPOP_CO",
        "AGRDE_10_FLPOP_CO", "AGRDE_20_FLPOP_CO", "AGRDE_30_FLPOP_CO",
        "AGRDE_40_FLPOP_CO", "AGRDE_50_FLPOP_CO", "AGRDE_60_ABOVE_FLPOP_CO",
        "TMZON_00_06_FLPOP_CO", "TMZON_06_11_FLPOP_CO", "TMZON_11_14_FLPOP_CO",
        "TMZON_14_17_FLPOP_CO", "TMZON_17_21_FLPOP_CO", "TMZON_21_24_FLPOP_CO",
        "MON_FLPOP_CO", "TUES_FLPOP_CO", "WED_FLPOP_CO", "THUR_FLPOP_CO",
        "FRI_FLPOP_CO", "SAT_FLPOP_CO", "SUN_FLPOP_CO",
    ],
    "sales": [
        "STDR_YYQU_CD", "TRDAR_SE_CD", "TRDAR_SE_CD_NM", "TRDAR_CD", "TRDAR_CD_NM",
        "SIGNGU_CD", "SIGNGU_CD_NM", "ADSTRD_CD", "ADSTRD_CD_NM",
        "SVC_INDUTY_CD", "SVC_INDUTY_CD_NM", "THSMON_SELNG_AMT", "THSMON_SELNG_CO",
        "MDWK_SELNG_AMT", "WKEND_SELNG_AMT", "MDWK_SELNG_CO", "WKEND_SELNG_CO",
        "MON_SELNG_AMT", "TUES_SELNG_AMT", "WED_SELNG_AMT", "THUR_SELNG_AMT",
        "FRI_SELNG_AMT", "SAT_SELNG_AMT", "SUN_SELNG_AMT",
        "TMZON_00_06_SELNG_AMT", "TMZON_06_11_SELNG_AMT", "TMZON_11_14_SELNG_AMT",
        "TMZON_14_17_SELNG_AMT", "TMZON_17_21_SELNG_AMT", "TMZON_21_24_SELNG_AMT",
    ],
    "stores": [
        "STDR_YYQU_CD", "TRDAR_SE_CD", "TRDAR_SE_CD_NM", "TRDAR_CD", "TRDAR_CD_NM",
        "SIGNGU_CD", "SIGNGU_CD_NM", "ADSTRD_CD", "ADSTRD_CD_NM",
        "SVC_INDUTY_CD", "SVC_INDUTY_CD_NM", "STOR_CO", "SIMILR_INDUTY_STOR_CO",
        "OPBIZ_RT", "OPBIZ_STOR_CO", "CLSBIZ_RT", "CLSBIZ_STOR_CO",
        "FRC_STOR_CO",
    ],
}


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''").replace("\\", "/")


def describe_csv(con: duckdb.DuckDBPyConnection, csv_path: Path) -> list[str]:
    query = f"DESCRIBE SELECT * FROM read_csv_auto('{sql_path(csv_path)}', header=true, sample_size=-1)"
    rows = con.execute(query).fetchall()
    return [str(row[0]) for row in rows]


def existing_columns(all_columns: Iterable[str], preferred: Iterable[str]) -> list[str]:
    available = set(all_columns)
    return [column for column in preferred if column in available]


def convert_one(
    con: duckdb.DuckDBPyConnection,
    role: str,
    csv_path: Path,
    parquet_path: Path,
) -> dict[str, object]:
    if not csv_path.exists():
        raise FileNotFoundError(f"원본 CSV를 찾지 못했습니다: {csv_path}")

    columns = describe_csv(con, csv_path)
    selected = existing_columns(columns, KEEP_COLUMNS[role])

    required = {
        "foot_traffic": {"STDR_YYQU_CD", "TRDAR_CD_NM", "TOT_FLPOP_CO"},
        "sales": {"STDR_YYQU_CD", "TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "THSMON_SELNG_AMT", "THSMON_SELNG_CO"},
        "stores": {"STDR_YYQU_CD", "TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "STOR_CO"},
    }[role]
    missing = sorted(required.difference(selected))
    if missing:
        raise ValueError(f"{csv_path.name} 필수 컬럼 누락: {', '.join(missing)}")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if parquet_path.exists():
        parquet_path.unlink()

    select_sql = ", ".join(quote_identifier(column) for column in selected)
    csv_ref = f"read_csv_auto('{sql_path(csv_path)}', header=true, sample_size=-1)"
    parquet_ref = sql_path(parquet_path)

    con.execute(
        f"""
        COPY (
            SELECT {select_sql}
            FROM {csv_ref}
        ) TO '{parquet_ref}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )

    row_count = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{parquet_ref}')").fetchone()[0])
    quarter_values = [
        int(row[0])
        for row in con.execute(
            f"SELECT DISTINCT TRY_CAST(STDR_YYQU_CD AS BIGINT) FROM read_parquet('{parquet_ref}') WHERE STDR_YYQU_CD IS NOT NULL ORDER BY 1"
        ).fetchall()
        if row[0] is not None
    ]

    return {
        "role": role,
        "source": str(csv_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "output": str(parquet_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "rows": row_count,
        "columns": selected,
        "quarters": quarter_values,
        "csv_bytes": csv_path.stat().st_size,
        "parquet_bytes": parquet_path.stat().st_size,
    }


def main() -> None:
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")

    results: list[dict[str, object]] = []
    for role, csv_path in SOURCES.items():
        print(f"변환 시작: {role} · {csv_path.name}")
        result = convert_one(con, role, csv_path, OUTPUTS[role])
        results.append(result)
        ratio = (
            float(result["parquet_bytes"]) / float(result["csv_bytes"]) * 100
            if result["csv_bytes"]
            else 0
        )
        print(
            f"완료: {result['rows']:,}행 · "
            f"CSV {int(result['csv_bytes']) / 1024 / 1024:.2f}MB → "
            f"Parquet {int(result['parquet_bytes']) / 1024 / 1024:.2f}MB "
            f"({ratio:.1f}%)"
        )

    manifest = {
        "engine": "DuckDB + Parquet",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "datasets": results,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n완료: {MANIFEST_PATH}")
    print("다음 명령: py test_phase2_query.py")


if __name__ == "__main__":
    main()
