# NEXT-SPOT Streamlit Community Cloud 배포 파일

## 1. GitHub에 올릴 파일

- `app.py`
- `market_data_loader.py`
- `requirements.txt`
- `.gitignore`
- `data/` 폴더 안의 분석용 CSV 또는 Excel 파일

## 2. Streamlit Community Cloud 설정

- Repository: GitHub에 올린 NEXT-SPOT 저장소
- Branch: `main`
- Main file path: `app.py`

## 3. Secrets 설정

Streamlit Cloud 앱 화면에서 `Settings > Secrets`에 아래 형식으로 입력한다.

```toml
GEMINI_API_KEY = "본인_Gemini_API_Key"
HF_TOKEN = "본인_HuggingFace_Token"
GEMINI_MODEL = "gemini-2.5-flash"
```

서울 열린데이터/소상공인 API 직접 호출 버전으로 확장할 경우 아래도 추가한다.

```toml
SEOUL_API_KEY = "서울열린데이터_API_Key"
SDSC_API_KEY = "소상공인_API_Key"
```

## 4. 로컬 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 5. 주의

- `.env` 파일은 GitHub에 올리지 않는다.
- 공공데이터 CSV가 너무 크면 핵심 파일만 `data/` 폴더에 넣는다.
- 생성 이미지는 `generated_images/`에 임시 저장되며 GitHub 업로드 대상이 아니다.
