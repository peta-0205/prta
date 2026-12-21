import io
import zipfile
from collections import defaultdict

import fitz  # PyMuPDF
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import streamlit as st

st.set_page_config(
    page_title="地理過去問 テーマ別自動分割アプリ",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 地理過去問 テーマ別自動分割アプリ")
st.write(
    "地理の過去問PDFをアップロードすると、Gemini APIが各ページ（地図・グラフ含む）を解析し、"
    "テーマごとにPDFを自動分割してダウンロードできます。"
)

with st.sidebar:
    st.header("⚙️ 設定")
    api_key = st.text_input(
        "Gemini APIキー",
        type="password",
        help="Google AI Studio で取得した無料APIキーを入力してください。",
    )
    default_themes = (
        "自然環境・地形\n気候\n農林水産業\n鉱工業・エネルギー\n"
        "人口・都市・村落\n文化・宗教・民族\n貿易・交通・観光\n"
        "地誌（地域別）\n地図・地理情報\nその他・表紙・解説"
    )
    themes_input = st.text_area(
        "分類するテーマ（1行に1つ）",
        value=default_themes,
        height=240,
    )
    themes = [t.strip() for t in themes_input.splitlines() if t.strip()]

    model_name = st.selectbox(
        "使用モデル",
        ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"],
        index=0,
        help="画像解析に強く高速なFlash-Liteモデルがおすすめです。",
    )
    dpi = st.slider(
        "解析時の画像解像度 (DPI)",
        min_value=72,
        max_value=200,
        value=120,
        step=12,
        help="高いほど細かい地図や文字を読めますが、処理が少し遅くなります。",
    )


class PageClassification(BaseModel):
    theme: str = Field(description="指定されたテーマリストの中から最も適切な1つ")
    reason: str = Field(description="そのテーマと判定した簡潔な理由（20文字程度）")


def classify_page_image(
    client: genai.Client,
    img_bytes: bytes,
    theme_list: list[str],
    model: str,
) -> PageClassification:
    themes_str = " / ".join(theme_list)
    prompt = f"""
あなたは高校地理の専門講師です。
添付された過去問PDFの1ページの画像（問題文、地図、グラフ、表など）を見て、
以下のテーマリストの中から最も中心となるテーマを1つだけ選んでください。

【テーマリスト】
{themes_str}

※表紙や目次、解答解説のみで特定の問題テーマに属さない場合は、リスト内の「その他」に該当するものを選択してください。
"""
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=PageClassification,
            temperature=0.1,
        ),
    )
    return PageClassification.model_validate_json(response.text)


def build_split_pdfs(
    pdf_bytes: bytes,
    page_results: list[dict],
) -> dict[str, bytes]:
    src_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    theme_to_pages = defaultdict(list)

    for res in page_results:
        theme_to_pages[res["theme"]].append(res["page_index"])

    split_pdfs = {}
    for theme, page_indices in theme_to_pages.items():
        new_doc = fitz.open()
        for idx in sorted(page_indices):
            new_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
        split_pdfs[theme] = new_doc.tobytes()
        new_doc.close()

    src_doc.close()
    return split_pdfs


uploaded_file = st.file_uploader("過去問PDFをアップロードしてください", type=["pdf"])

if uploaded_file is not None:
    pdf_bytes = uploaded_file.read()
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total_pages = len(doc)

    st.info(f"📄 **{uploaded_file.name}** を読み込みました（全 {total_pages} ページ）")

    col1, col2 = st.columns(2)
    with col1:
        start_page = st.number_input("開始ページ", min_value=1, max_value=total_pages, value=1)
    with col2:
        end_page = st.number_input(
            "終了ページ", min_value=start_page, max_value=total_pages, value=total_pages
        )

    if st.button("🚀 AIでテーマ別に解析・分割する", type="primary"):
        if not api_key:
            st.error("サイドバーに Gemini APIキー を入力してください。")
            st.stop()
        if not themes:
            st.error("分類するテーマを1つ以上入力してください。")
            st.stop()

        client = genai.Client(api_key=api_key)
        progress_bar = st.progress(0, text="解析を準備中...")
        status_text = st.empty()

        results = []
        target_pages = list(range(start_page - 1, end_page))

        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            for i, page_idx in enumerate(target_pages):
                status_text.text(f"解析中... ({page_idx + 1} / {end_page} ページ)")
                page = doc[page_idx]
                pix = page.get_pixmap(dpi=dpi)
                img_bytes = pix.tobytes("png")

                try:
                    classification = classify_page_image(client, img_bytes, themes, model_name)
                    chosen_theme = (
                        classification.theme
                        if classification.theme in themes
                        else themes[-1]
                    )
                    reason = classification.reason
                except Exception as e:
                    chosen_theme = "エラー（未分類）"
                    reason = str(e)

                results.append(
                    {
                        "page_num": page_idx + 1,
                        "page_index": page_idx,
                        "theme": chosen_theme,
                        "reason": reason,
                    }
                )
                progress_bar.progress((i + 1) / len(target_pages))

        status_text.success("✅ 全ページの解析が完了しました！")
        st.session_state["results"] = results
        st.session_state["pdf_bytes"] = pdf_bytes
        st.session_state["base_name"] = uploaded_file.name.rsplit(".", 1)[0]

if "results" in st.session_state:
    results = st.session_state["results"]
    st.divider()
    st.subheader("📊 判定結果")

    st.dataframe(
        [
            {
                "ページ": f"P.{r['page_num']}",
                "判定テーマ": r["theme"],
                "判定理由": r["reason"],
            }
            for r in results
        ],
        use_container_width=True,
        hide_index=True,
    )

    split_pdfs = build_split_pdfs(st.session_state["pdf_bytes"], results)
    base_name = st.session_state["base_name"]

    st.subheader("📥 テーマ別PDFダウンロード")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for theme, data in split_pdfs.items():
            safe_theme = theme.replace("/", "_").replace("\\", "_")
            zf.writestr(f"{base_name}_{safe_theme}.pdf", data)
    zip_buffer.seek(0)

    st.download_button(
        label="📦 すべてのテーマ別PDFをZIPで一括ダウンロード",
        data=zip_buffer,
        file_name=f"{base_name}_テーマ別分割.zip",
        mime="application/zip",
        type="primary",
    )

    cols = st.columns(2)
    for idx, (theme, data) in enumerate(split_pdfs.items()):
        page_nums = [r["page_num"] for r in results if r["theme"] == theme]
        safe_theme = theme.replace("/", "_").replace("\\", "_")
        with cols[idx % 2]:
            st.download_button(
                label=f"📄 {theme}（{len(page_nums)}ページ: P.{', '.join(map(str, page_nums))}）",
                data=data,
                file_name=f"{base_name}_{safe_theme}.pdf",
                mime="application/pdf",
                key=f"dl_{idx}_{theme}",
            )
