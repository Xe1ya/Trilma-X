"""
Trilma — Multi-AI Search Engine
------------------------------------------------------------
Google Gemini / Cohere Command R+ / Groq Llama 3.3 の3モデルに
concurrent.futures で並列問い合わせを行い、Cohere (Command R+) を
要約エンジンとして優先使用し、3者の共通点・相違点を整理して表示する Streamlit アプリ。

依存パッケージのインストール:
    pip install streamlit google-genai cohere groq

起動方法:
    streamlit run trios_app.py
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

# =========================================================
# 0. 各社SDKの読み込み
# =========================================================

try:
    from google import genai as google_genai
    GOOGLE_SDK_AVAILABLE = True
except ImportError:
    GOOGLE_SDK_AVAILABLE = False

try:
    import cohere
    COHERE_SDK_AVAILABLE = True
except ImportError:
    COHERE_SDK_AVAILABLE = False

try:
    from groq import Groq
    GROQ_SDK_AVAILABLE = True
except ImportError:
    GROQ_SDK_AVAILABLE = False


APP_NAME = "Trilma"

# モデル定義
GEMINI_MODEL = "gemini-3.6-flash"
COHERE_MODEL = "command-r-plus-08-2024"
GROQ_MODEL = "llama-3.3-70b-versatile"

SUMMARY_SIMILARITY_THRESHOLD = 0.55

st.set_page_config(
    page_title=f"{APP_NAME} | Multi-AI Search",
    page_icon="🔺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 1. 各AIプロバイダーからの回答取得（レイテンシ計測機能付き）
# =========================================================

def fetch_gemini_response(query: str, api_key: str) -> Dict[str, Any]:
    provider = "Gemini"
    model_name = GEMINI_MODEL
    start_time = time.perf_counter()

    if not api_key:
        return {"provider": provider, "model": model_name, "text": None, "error": "APIキー未入力", "status": "error", "latency": 0.0}
    if not GOOGLE_SDK_AVAILABLE:
        return {
            "provider": provider, "model": model_name, "text": None,
            "error": "google-genai パッケージ未インストール (`pip install google-genai`)",
            "status": "error", "latency": 0.0,
        }
    try:
        client = google_genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model_name, contents=query)
        text = (response.text or "").strip()
        elapsed = time.perf_counter() - start_time
        if not text:
            raise ValueError("空の応答が返されました")
        return {"provider": provider, "model": model_name, "text": text, "error": None, "status": "success", "latency": elapsed}
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        return {"provider": provider, "model": model_name, "text": None, "error": f"{type(e).__name__}: {e}", "status": "error", "latency": elapsed}


def fetch_cohere_response(query: str, api_key: str) -> Dict[str, Any]:
    provider = "Command R+"
    model_name = COHERE_MODEL
    start_time = time.perf_counter()

    if not api_key:
        return {"provider": provider, "model": model_name, "text": None, "error": "APIキー未入力", "status": "error", "latency": 0.0}
    if not COHERE_SDK_AVAILABLE:
        return {
            "provider": provider, "model": model_name, "text": None,
            "error": "cohere パッケージ未インストール (`pip install cohere`)",
            "status": "error", "latency": 0.0,
        }
    try:
        client = cohere.ClientV2(api_key=api_key)
        response = client.chat(
            model=model_name,
            messages=[{"role": "user", "content": query}],
        )
        text = (response.message.content[0].text or "").strip()
        elapsed = time.perf_counter() - start_time
        if not text:
            raise ValueError("空の応答が返されました")
        return {"provider": provider, "model": model_name, "text": text, "error": None, "status": "success", "latency": elapsed}
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        return {"provider": provider, "model": model_name, "text": None, "error": f"{type(e).__name__}: {e}", "status": "error", "latency": elapsed}


def fetch_groq_response(query: str, api_key: str) -> Dict[str, Any]:
    provider = "Llama 3.3"
    model_name = GROQ_MODEL
    start_time = time.perf_counter()

    if not api_key:
        return {"provider": provider, "model": model_name, "text": None, "error": "APIキー未入力", "status": "error", "latency": 0.0}
    if not GROQ_SDK_AVAILABLE:
        return {
            "provider": provider, "model": model_name, "text": None,
            "error": "groq パッケージ未インストール (`pip install groq`)",
            "status": "error", "latency": 0.0,
        }
    try:
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": query}],
        )
        text = (completion.choices[0].message.content or "").strip()
        elapsed = time.perf_counter() - start_time
        if not text:
            raise ValueError("空の応答が返されました")
        return {"provider": provider, "model": model_name, "text": text, "error": None, "status": "success", "latency": elapsed}
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        return {"provider": provider, "model": model_name, "text": None, "error": f"{type(e).__name__}: {e}", "status": "error", "latency": elapsed}


def fetch_all_responses(query: str, api_keys: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    """並列に問い合わせを実施"""
    fetchers = {
        "gemini": (fetch_gemini_response, api_keys.get("google", "")),
        "cohere": (fetch_cohere_response, api_keys.get("cohere", "")),
        "groq": (fetch_groq_response, api_keys.get("groq", "")),
    }

    results: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_to_key = {
            executor.submit(fn, query, key): name
            for name, (fn, key) in fetchers.items()
        }
        for future in concurrent.futures.as_completed(future_to_key):
            name = future_to_key[future]
            try:
                results[name] = future.result()
            except Exception as e:
                results[name] = {
                    "provider": name,
                    "model": "unknown",
                    "text": None,
                    "error": f"実行時エラー: {type(e).__name__}: {e}",
                    "status": "error",
                    "latency": 0.0,
                }

    return {name: results[name] for name in fetchers if name in results}


# =========================================================
# 2. サマリーエンジン
# =========================================================

def summarize_with_cohere(responses: Dict[str, Dict[str, Any]], cohere_api_key: str) -> Optional[Dict[str, Any]]:
    """Cohere Command R+ による要約"""
    if not cohere_api_key or not COHERE_SDK_AVAILABLE:
        return None

    successful = {r["provider"]: r["text"] for r in responses.values() if r["status"] == "success"}
    if len(successful) < 2:
        return None

    prompt = _build_summary_prompt(successful)

    try:
        client = cohere.ClientV2(api_key=cohere_api_key)
        response = client.chat(
            model=COHERE_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "あなたは客観的なデータアナリストです。"
                        "提供された複数のAIによる回答を分析し、共通して一致しているファクト（事実）と、"
                        "それぞれのAIが持つ独自の視点・追加情報を抽出してください。"
                        "出力は厳密に指定されたJSONフォーマットのみとし、コードブロック(```)や前後の解説テキストは一切含めないでください。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        raw_text = response.message.content[0].text
        return _parse_summary_json(raw_text)
    except Exception as e:
        st.warning(f"⚠️ Cohere要約エラーのため簡易ロジックに切替: {e}")
        return None


def _build_summary_prompt(successful: Dict[str, str]) -> str:
    sections = [f"【{name}の回答】\n{text}" for name, text in successful.items()]
    joined = "\n\n".join(sections)
    return (
        f"{joined}\n\n"
        "各AIの回答を比較分析し、以下のJSON形式のみで出力してください:\n"
        "{\n"
        '  "common_facts": ["共通する事実・見解1", "共通する事実・見解2"],\n'
        '  "unique_points": {\n'
        '    "AI名": ["そのAI特有の視点や詳細1", "補足情報2"]\n'
        "  }\n"
        "}"
    )


def _parse_summary_json(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        if "common_facts" in data and "unique_points" in data:
            return data
    except json.JSONDecodeError:
        pass
    return None


def summarize_with_heuristic(responses: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """difflib によるフォールバック要約"""
    successful = {r["provider"]: r["text"] for r in responses.values() if r["status"] == "success"}
    names = list(successful.keys())
    if len(names) < 2:
        return {"common_facts": [], "unique_points": {n: [] for n in names}}

    def split_sentences(text: str) -> List[str]:
        cleaned = re.sub(r"\n+", " ", text)
        return [s.strip() for s in re.split(r"(?<=[。！？\?!])", cleaned) if len(s.strip()) > 5]

    sentence_map = {name: split_sentences(t) for name, t in successful.items()}
    used = {name: [False] * len(s) for name, s in sentence_map.items()}
    common_facts: List[str] = []
    base_name = names[0]

    for i, base_sentence in enumerate(sentence_map[base_name]):
        if used[base_name][i]:
            continue
        match_positions = {base_name: i}
        for other_name in names[1:]:
            best_j, best_score = None, 0.0
            for j, other_sentence in enumerate(sentence_map[other_name]):
                if used[other_name][j]:
                    continue
                score = SequenceMatcher(None, base_sentence, other_sentence).ratio()
                if score > best_score:
                    best_score, best_j = score, j
            if best_j is not None and best_score >= SUMMARY_SIMILARITY_THRESHOLD:
                match_positions[other_name] = best_j
            else:
                match_positions = None
                break

        if match_positions:
            common_facts.append(base_sentence)
            for name, idx in match_positions.items():
                used[name][idx] = True

    unique_points = {
        name: [s for idx, s in enumerate(sents) if not used[name][idx]]
        for name, sents in sentence_map.items()
    }
    return {"common_facts": common_facts, "unique_points": unique_points}


def build_summary(responses: Dict[str, Dict[str, Any]], cohere_api_key: str) -> Tuple[Dict[str, Any], str]:
    cohere_summary = summarize_with_cohere(responses, cohere_api_key)
    if cohere_summary is not None:
        return cohere_summary, "cohere"
    return summarize_with_heuristic(responses), "heuristic"


# =========================================================
# 3. UI レンダリング
# =========================================================

def render_sidebar() -> Dict[str, str]:
    with st.sidebar:
        st.title(f"🔺 {APP_NAME}")
        st.caption("マルチAI並列検索 Engine")
        st.markdown("---")

        st.subheader("🔑 APIキー設定")
        google_key = st.text_input("Google API Key", type="password", key="key_google")
        cohere_key = st.text_input("Cohere API Key", type="password", key="key_cohere")
        groq_key = st.text_input("Groq API Key", type="password", key="key_groq")

        st.markdown("---")
        with st.expander("📦 SDK 状態確認"):
            st.markdown(f"- **google-genai**: {'🟢 OK' if GOOGLE_SDK_AVAILABLE else '🔴 未インストール'}")
            st.markdown(f"- **cohere**: {'🟢 OK' if COHERE_SDK_AVAILABLE else '🔴 未インストール'}")
            st.markdown(f"- **groq**: {'🟢 OK' if GROQ_SDK_AVAILABLE else '🔴 未インストール'}")

    return {"google": google_key, "cohere": cohere_key, "groq": groq_key}


def render_summary_section(summary: Dict[str, Any], engine_used: str) -> None:
    st.markdown("### 📊 統合アナリシス")
    
    badge = "🧠 Cohere (Command R+) 要約" if engine_used == "cohere" else "⚙️ 簡易テキスト分析（フォールバック）"
    st.caption(f"分析エンジン: **{badge}**")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### ✅ 共通見解（合意事項）")
        facts = summary.get("common_facts", [])
        if facts:
            for fact in facts:
                st.markdown(f"- {fact}")
        else:
            st.info("すべてのAIで完全一致する共通見解は検出されませんでした。")

    with col2:
        st.markdown("#### 🔀 各AI独自の視点・追加情報")
        unique_points = summary.get("unique_points", {})
        has_unique = False
        for name, points in unique_points.items():
            if points:
                has_unique = True
                st.markdown(f"**{name}**")
                for p in points[:4]:  # 最大4件まで表示
                    st.markdown(f"- {p}")
        if not has_unique:
            st.info("独自の差分視点は検出されませんでした。")


def render_responses_section(responses: Dict[str, Dict[str, Any]]) -> None:
    st.markdown("### 🗂 各AIモデルの個別回答")
    cols = st.columns(len(responses))

    for col, (key, result) in zip(cols, responses.items()):
        with col:
            status_icon = "🟢" if result["status"] == "success" else "🔴"
            latency_str = f"{result['latency']:.2f}s" if result['latency'] > 0 else "-"
            
            st.markdown(f"#### {status_icon} {result['provider']}")
            st.caption(f"モデル: `{result['model']}` | 応答時間: `{latency_str}`")

            if result["status"] == "success":
                st.markdown(result["text"])
            else:
                st.error(f"取得失敗: {result['error']}")


def main() -> None:
    api_keys = render_sidebar()

    st.title("🔺 TriOS Multi-AI Search")
    st.write("Google Gemini / Cohere Command R+ / Groq Llama 3.3 を同時に呼び出し、結果を自動整理・比較します。")

    query = st.text_input(
        "検索クエリを入力",
        placeholder="例: 量子コンピューティングの実用化における技術的課題を3点挙げて",
    )

    if st.button("🚀 検索＆分析を実行", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("検索クエリを入力してください。")
            return
        if not any(api_keys.values()):
            st.error("少なくとも1つのAPIキーを設定してください。")
            return

        with st.status("AIモデルに問い合わせ中...", expanded=True) as status:
            start_total = time.perf_counter()
            responses = fetch_all_responses(query, api_keys)
            total_elapsed = time.perf_counter() - start_total
            
            status.update(
                label=f"完了 ({total_elapsed:.2f} 秒)",
                state="complete",
                expanded=False,
            )

        st.session_state["query"] = query
        st.session_state["responses"] = responses
        st.session_state["api_keys"] = api_keys

    if "responses" in st.session_state:
        responses = st.session_state["responses"]
        summary, engine_used = build_summary(responses, st.session_state["api_keys"].get("cohere", ""))

        st.divider()
        render_summary_section(summary, engine_used)
        st.divider()
        render_responses_section(responses)


if __name__ == "__main__":
    main()
