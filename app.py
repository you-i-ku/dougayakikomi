import streamlit as st
import os
import pandas as pd
from pdf_pipeline import generate_pdf
from video_pipeline import process_video_with_subs_and_timer

# --- 設定 ---
st.set_page_config(page_title="台本作成ツール", page_icon="🎬", layout="wide")

# タイトル
st.title("🎬 台本・字幕付き動画 自動作成ツール")
st.markdown("""
動画ファイルをアップロードして、「台本用PDF(縦書き)」と「字幕＆タイマー付き動画」を自動作成します。
""")

# --- セッションステート初期化 ---
if "pipeline_stage" not in st.session_state:
    st.session_state.pipeline_stage = "upload" # upload -> edit_script -> generate_output
if "extracted_data" not in st.session_state:
    st.session_state.extracted_data = [] # 抽出されたセリフと話者のリスト
if "speaker_mapping" not in st.session_state:
    st.session_state.speaker_mapping = {} # SPEAKER_00 -> 太郎 のマッピング辞書

# --- サイドバー (設定) ---
with st.sidebar:
    st.header("⚙️ 設定")

    engine = st.radio(
        "解析エンジン",
        ["ハイブリッド (ローカル + Gemini校正)", "ローカルのみ (Whisper + pyannote)"],
        help="ハイブリッド: ローカルで正確な解析 → Geminiでテキスト校正+キャラ名特定（推奨）\nローカルのみ: オフライン完結・GPU使用（要HFトークン）"
    )
    use_hybrid = "ハイブリッド" in engine

    st.markdown("---")

    st.markdown("""
    **【Hugging Face トークンの取得方法】**
    1. [Hugging Face](https://huggingface.co/join) に無料登録・ログイン
    2. [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) を開き、規約に同意
    3. [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) も同様に同意
    4. [Access Tokens](https://huggingface.co/settings/tokens) で「New token」→ Readで作成
    """)
    hf_token = st.text_input("🔑 Hugging Face Token", type="password")
    if not hf_token:
        st.warning("HFトークンを入力してください。")

    if use_hybrid:
        st.markdown("---")
        st.markdown("""
        **【Gemini API キーの取得方法】**
        1. [Google AI Studio](https://aistudio.google.com/) にログイン
        2. 「Get API key」→「Create API key」
        3. 生成されたキーをコピー

        無料枠: 1日250話まで無料（$0）
        """)
        gemini_api_key = st.text_input("🔑 Gemini API Key", type="password")
        if not gemini_api_key:
            st.warning("Gemini API Keyを入力してください。")
    else:
        gemini_api_key = ""

    st.markdown("---")

    anime_title = st.text_input(
        "作品名（任意）",
        placeholder="例: 恋は雨上がりのように",
        help="入力するとGeminiがキャラ名を特定します（ハイブリッドモード時のみ有効）"
    )

    num_speakers = st.number_input(
        "想定話者数（0=自動）",
        min_value=0, max_value=20, value=0,
        help="キャラクター数が分かる場合に入力すると話者分離の精度が上がります"
    )

    st.markdown("---")

    # --- 詳細設定 ---
    with st.expander("🔧 詳細設定（音声処理・Whisperパラメータ）", expanded=False):

        st.caption("Whisper VAD（発話区間検出）")
        vad_threshold = st.slider(
            "VAD閾値",
            min_value=0.01, max_value=0.99, value=0.25, step=0.01,
            help="音声検出の感度。低い→小声も拾うが歌も拾いやすい。高い→セリフを取りこぼしやすい。推奨0.25"
        )
        vad_min_silence_ms = st.number_input(
            "最小無音時間 (ms)",
            min_value=10, max_value=10000, value=300, step=50,
            help="この時間以上の無音でセグメントを分割。短い→細切れ（セグメント増）。長い→結合（セグメント減）。推奨300"
        )
        vad_min_speech_ms = st.number_input(
            "最小発話時間 (ms)",
            min_value=0, max_value=5000, value=100, step=10,
            help="これより短い発話は無視。0=全て拾う。短い相づち用なら50-100ms"
        )
        vad_speech_pad_ms = st.number_input(
            "発話パディング (ms)",
            min_value=0, max_value=10000, value=500, step=50,
            help="発話区間の前後に追加する余白。大きい→セグメント同士が結合されやすい。推奨500"
        )

        st.markdown("---")
        st.caption("Whisper内部フィルタ")
        no_speech_threshold = st.slider(
            "非音声判定閾値 (no_speech_threshold)",
            min_value=0.0, max_value=1.0, value=0.3, step=0.01,
            help="Whisper内部の非音声判定。低い→多く拾う。高い→厳密。推奨0.3"
        )
        no_speech_skip = st.slider(
            "非音声スキップ閾値 (no_speech_prob)",
            min_value=0.0, max_value=1.0, value=0.6, step=0.01,
            help="この確率を超えるセグメントをスキップ。低い→多く弾く。1.0=全部通す。推奨0.6"
        )

    st.markdown("---")
    st.subheader("実験的機能")
    use_speech_filter = st.checkbox(
        "🔎 音声/音楽分類フィルタ (inaSpeechSegmenter)",
        value=False,
        help="ONにするとWhisperの前に音声/音楽を分類し、音楽区間を除外します。OP/ED歌の混入防止に有効ですが、誤判定リスクあり。分類結果はログに出力されます。"
    )
    keep_audio = st.checkbox(
        "🔊 出力動画に音声を残す",
        value=False,
        help="ONにすると元音声付きで出力。字幕タイミングの確認に便利です"
    )

    # 設定値をまとめる
    audio_settings = {
        "vad_threshold": float(vad_threshold),
        "vad_min_silence_ms": int(vad_min_silence_ms),
        "vad_min_speech_ms": int(vad_min_speech_ms),
        "vad_speech_pad_ms": int(vad_speech_pad_ms),
        "no_speech_threshold": float(no_speech_threshold),
        "no_speech_skip": float(no_speech_skip),
    }


# --- 動画プレビュー（アップロード後は常に表示） ---
if st.session_state.pipeline_stage != "upload" and os.path.exists("temp_input_video.mp4"):
    with st.expander("🎬 アップロード動画を再生", expanded=False):
        st.video("temp_input_video.mp4")

# --- ステージ1: アップロード・抽出 ---
if st.session_state.pipeline_stage == "upload":
    st.header("1. 動画のアップロードと解析")

    uploaded_file = st.file_uploader("処理する動画ファイルを選択（またはドラッグ＆ドロップ）", type=["mp4", "mov", "avi"])

    if uploaded_file is not None:
        st.video(uploaded_file)

        if st.button("🚀 解析スタート (Whisper + pyannote)", type="primary"):
            # バリデーション
            if not hf_token:
                st.error("左側メニューで Hugging Face トークンを入力してください！")
            else:
                # 一時ファイルとして保存
                temp_video_path = "temp_input_video.mp4"
                with open(temp_video_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # --- 進捗表示 ---
                progress_bar = st.progress(0, text="処理を開始しています...")

                total_steps = 6 if use_speech_filter else 5

                if use_speech_filter:
                    step_labels = {
                        1: f"📦 ステップ 1/{total_steps}: 音声抽出",
                        2: f"🎵 ステップ 2/{total_steps}: BGM・効果音分離（Demucs）",
                        3: f"🔎 ステップ 3/{total_steps}: 音声/音楽分類",
                        4: f"🎤 ステップ 4/{total_steps}: 文字起こし（Whisper）",
                        5: f"🗣️ ステップ 5/{total_steps}: 話者分離（pyannote）",
                        6: f"🔗 ステップ 6/{total_steps}: 結果統合",
                    }
                else:
                    step_labels = {
                        1: f"📦 ステップ 1/{total_steps}: 音声抽出",
                        2: f"🎵 ステップ 2/{total_steps}: BGM・効果音分離（Demucs）",
                        3: f"🎤 ステップ 3/{total_steps}: 文字起こし（Whisper）",
                        4: f"🗣️ ステップ 4/{total_steps}: 話者分離（pyannote）",
                        5: f"🔗 ステップ 5/{total_steps}: 結果統合",
                    }

                status_container = st.status("🔄 ローカル解析を実行中...", expanded=True)

                def progress_callback(step, total, message):
                    progress_value = step / total_steps
                    progress_bar.progress(progress_value, text=f"{step_labels.get(step, '')} — {message}")
                    status_container.write(message)

                try:
                    from audio_pipeline import run_pipeline
                    merged_data, name_candidates = run_pipeline(
                        temp_video_path, hf_token,
                        num_speakers=int(num_speakers),
                        use_speech_filter=use_speech_filter,
                        audio_settings=audio_settings,
                        progress_callback=progress_callback
                    )

                    progress_bar.progress(1.0, text=f"✅ ローカル解析完了！ {len(merged_data)} セグメント検出")
                    status_container.update(label=f"✅ ローカル解析完了 — {len(merged_data)} セグメント", state="complete", expanded=False)

                    st.session_state.extracted_data = merged_data
                    st.session_state.name_candidates = name_candidates
                    st.session_state.gemini_applied = False

                    # 初期マッピングの作成
                    unique_speakers = list(set([item["speaker"] for item in merged_data]))
                    for spk in unique_speakers:
                        if spk not in st.session_state.speaker_mapping:
                            st.session_state.speaker_mapping[spk] = spk

                    st.session_state.pipeline_stage = "edit_script"
                    st.rerun()
                except Exception as e:
                    progress_bar.progress(0, text="❌ エラーが発生しました")
                    status_container.update(label="❌ エラーが発生しました", state="error", expanded=True)
                    st.error(f"エラー詳細: {e}")
                    import traceback
                    st.code(traceback.format_exc(), language="text")

# --- ステージ2: 確認・Gemini校正・編集 ---
elif st.session_state.pipeline_stage == "edit_script":
    gemini_done = st.session_state.get("gemini_applied", False)
    seg_count = len(st.session_state.extracted_data)

    if gemini_done:
        st.header("2. 台本・話者の確認と編集（Gemini校正済み）")
    else:
        st.header("2. 台本・話者の確認と編集（Whisper生データ）")

    st.info(f"検出セグメント数: **{seg_count}** 件")

    # --- Gemini校正ボタン（未適用の場合のみ表示） ---
    if not gemini_done and use_hybrid:
        st.markdown("---")
        st.subheader("🤖 Gemini校正")
        st.write("Whisperの結果を確認してOKなら、Geminiでテキスト校正+キャラ名特定を実行できます。")
        if not gemini_api_key:
            st.warning("左側メニューで Gemini API Key を入力してください。")
        elif st.button("🤖 Gemini校正を実行", type="primary"):
            with st.spinner("Geminiでテキスト校正中..."):
                try:
                    from gemini_pipeline import refine_with_gemini, _extract_name_candidates
                    refined = refine_with_gemini(
                        "temp_input_video.mp4",
                        st.session_state.extracted_data,
                        gemini_api_key,
                        anime_title=anime_title
                    )
                    st.session_state.extracted_data = refined
                    st.session_state.name_candidates = _extract_name_candidates(refined)
                    st.session_state.gemini_applied = True

                    # 新しい話者IDがあればマッピングに追加
                    for item in refined:
                        spk = item.get("speaker", "")
                        if spk not in st.session_state.speaker_mapping:
                            st.session_state.speaker_mapping[spk] = spk

                    st.success(f"Gemini校正完了！ {len(refined)} セグメント")
                    st.rerun()
                except Exception as e:
                    st.error(f"Gemini校正エラー: {e}")
                    import traceback
                    st.code(traceback.format_exc(), language="text")
        st.markdown("---")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("🗣️ 話者マッピング")
        st.write("自動判定された話者IDに、実際の名前（太郎、次郎など）を割り当ててください。")

        candidates = st.session_state.get("name_candidates", [])
        if candidates:
            st.caption(f"💡 名前候補（テキストから抽出）: {', '.join(candidates[:8])}")

        new_mapping = {}
        for spk_id, current_name in st.session_state.speaker_mapping.items():
            new_mapping[spk_id] = st.text_input(f"{spk_id}", value=current_name)

        if st.button("🔄 マッピングを更新"):
            st.session_state.speaker_mapping = new_mapping
            st.success("話者名を更新しました！")

    with col2:
        st.subheader("📝 セリフの確認・修正")

        # DataFrameに変換してデータエディターで編集可能にする
        df = pd.DataFrame(st.session_state.extracted_data)

        # 話者名（実名）のカラムを追加して表示用にする
        df["speaker_name"] = df["speaker"].apply(lambda x: st.session_state.speaker_mapping.get(x, x))

        # 列の並びと表示名の設定
        edited_df = st.data_editor(
            df[["start", "end", "speaker_name", "text", "speaker"]],
            column_config={
                "start": st.column_config.NumberColumn("開始(秒)", format="%.2f"),
                "end": st.column_config.NumberColumn("終了(秒)", format="%.2f"),
                "speaker_name": st.column_config.TextColumn("話者名", disabled=True),
                "text": st.column_config.TextColumn("セリフ"),
                "speaker": None # 非表示（内部ID）
            },
            hide_index=True,
            num_rows="dynamic",
            use_container_width=True,
        )

        # 編集結果をセッションに反映
        if not edited_df.equals(df[["start", "end", "speaker_name", "text", "speaker"]]):
            updated_data = edited_df.to_dict("records")
            st.session_state.extracted_data = updated_data

    st.markdown("---")

    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("⬅️ 前に戻る（やり直す）"):
            st.session_state.pipeline_stage = "upload"
            st.rerun()
    with btn_col3:
        if st.button("✨ 最終出力 (PDF & 字幕付き動画作成)", type="primary"):
            st.session_state.pipeline_stage = "generate_output"
            st.rerun()


# --- ステージ3: 最終出力 ---
elif st.session_state.pipeline_stage == "generate_output":
    st.header("3. 最終出力 (PDF & 動画) 作成")

    output_pdf = "output_script.pdf"
    output_video = "output_video.mp4"

    # 既に生成済みかチェック（リロード時の再生成防止）
    already_generated = st.session_state.get("output_generated", False)

    if not already_generated:
        # 処理用データに最新の話者名を反映
        final_data = []
        for item in st.session_state.extracted_data:
            spk_id = item.get("speaker", "")
            spk_name = st.session_state.speaker_mapping.get(spk_id, spk_id)
            final_data.append({
                "start": item["start"],
                "end": item["end"],
                "speaker_name": spk_name,
                "text": item["text"]
            })

        with st.spinner("PDFを生成中..."):
            try:
                generate_pdf(final_data, output_pdf)
                st.success("✅ PDF生成完了！")
            except Exception as e:
                st.error(f"PDF生成エラー: {e}")
                import traceback
                st.code(traceback.format_exc(), language="text")

        with st.spinner("動画に字幕とタイマーを焼き込み中..."):
            try:
                process_video_with_subs_and_timer("temp_input_video.mp4", final_data, output_video, keep_audio=keep_audio)
                st.success("✅ 動画エンコード完了！")
            except Exception as e:
                st.error(f"動画生成エラー: {e}")
                import traceback
                st.code(traceback.format_exc(), language="text")

        st.session_state.output_generated = True
    else:
        st.success("✅ PDF・動画は生成済みです。")

    st.markdown("### 🎉 全ての処理が完了しました！以下のボタンからダウンロードできます。")

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        if os.path.exists(output_pdf):
            with open(output_pdf, "rb") as f:
                st.download_button("📄 PDF台本をダウンロード", data=f, file_name="script.pdf", mime="application/pdf", type="primary", use_container_width=True)
    with col_dl2:
        if os.path.exists(output_video):
            with open(output_video, "rb") as f:
                st.download_button("🎬 字幕付き動画をダウンロード", data=f, file_name="subtitled_video.mp4", mime="video/mp4", type="primary", use_container_width=True)

    st.markdown("---")
    if st.button("🔄 最初からやり直す (データクリア)"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
