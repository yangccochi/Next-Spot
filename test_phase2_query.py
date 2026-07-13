from __future__ import annotations

from market_query_engine import build_market_dataset, summarize_market_dataset


def main() -> None:
    dataset = build_market_dataset(
        location="성수",
        selected_gu="성동구",
        business_type="카페",
    )
    summary = summarize_market_dataset(dataset, business_type="카페", expected_price=12000)

    print("엔진:", summary.get("engine"))
    print("기준 분기:", summary.get("data_quarter_label"))
    print("파일 수:", summary.get("file_count"))
    print("매칭 소스:", summary.get("matched_file_count"))
    print("분석 레코드:", f"{summary.get('row_count', 0):,}")
    print("유동인구:", f"{summary.get('estimated_foot_traffic_total', 0):,}")
    print("선택 업종 매출:", f"{summary.get('estimated_sales_total', 0):,}")
    print("객단가:", f"{summary.get('avg_payment', 0):,}")
    print("전체 점포:", f"{summary.get('store_count_total', 0):,}")
    print("선택 업종 점포:", f"{summary.get('target_store_count', 0):,}")
    print("피크 시간대:", summary.get("peak_time"))
    print("데이터 신뢰도:", summary.get("data_confidence_score"))

    assert summary.get("file_count") == 3, "Parquet 파일 3개가 필요합니다."
    assert summary.get("matched_file_count", 0) > 0, "성수 지역 매칭 결과가 없습니다."
    assert summary.get("estimated_foot_traffic_total", 0) > 0, "유동인구 집계 실패"
    assert summary.get("estimated_sales_total", 0) > 0, "매출 집계 실패"
    assert summary.get("store_count_total", 0) > 0, "점포 집계 실패"

    print("\nPhase 2 데이터 엔진 테스트 통과")


if __name__ == "__main__":
    main()
