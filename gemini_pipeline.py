"""
Gemini 2.5 Flash を使った文字起こしパイプライン。

2つのモード:
  1. refine_with_gemini(): ローカルパイプライン(Whisper+pyannote)の出力をGeminiで校正（推奨）
  2. run_gemini_pipeline(): Gemini単体で文字起こし+話者分離（フォールバック用）
"""
import os
import sys
import re
import json
import subprocess
import logging
import time

logger = logging.getLogger(__name__)


def log(msg):
    logger.info(msg)
    sys.stdout.flush()


def _get_ffmpeg_path():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _extract_audio_mp3(video_path: str, output_path: str) -> str:
    """動画からMP3音声を抽出（Gemini API用、アップロードサイズ削減のため）"""
    log("[音声抽出] FFmpegでMP3音声を抽出しています...")
    ffmpeg_exe = _get_ffmpeg_path()
    command = [
        ffmpeg_exe, "-y", "-i", video_path,
        "-vn", "-acodec", "libmp3lame", "-ar", "16000", "-ac", "1", "-q:a", "5",
        output_path
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log("[音声抽出] 完了")
    return output_path


def _extract_name_candidates(segments: list) -> list:
    """文字起こし結果から人名候補を抽出（「〜さん」「〜ちゃん」等のパターン）"""
    pattern = r'([ァ-ヶーぁ-ん一-龥々]{1,8})(さん|ちゃん|くん|先輩|先生|さま|様)'
    name_counts = {}
    for item in segments:
        for name, _ in re.findall(pattern, item.get("text", "")):
            name_counts[name] = name_counts.get(name, 0) + 1
    return [n for n, c in sorted(name_counts.items(), key=lambda x: -x[1]) if c >= 2]


def _fix_punctuation(text: str) -> str:
    """句読点が先頭に来ている場合、前のセグメントの末尾に属すべきものとして除去する"""
    return re.sub(r'^[。、？！?!．，]+', '', text).strip()


def _repair_truncated_json(text: str) -> str:
    """トークン上限で切れた不完全なJSONを修復する"""
    text = text.rstrip()
    # 末尾の不完全なオブジェクトを除去（最後の完全な } まで巻き戻す）
    last_brace = text.rfind("}")
    if last_brace == -1:
        return "[]"
    text = text[:last_brace + 1]
    # 配列の閉じ括弧がなければ追加
    if not text.rstrip().endswith("]"):
        text = text.rstrip().rstrip(",") + "\n]"
    return text


def _deduplicate_consecutive(segments: list) -> list:
    """同一テキスト+同一話者の連続重複を除去（ハルシネーション対策）"""
    if not segments:
        return segments
    result = [segments[0]]
    for item in segments[1:]:
        prev = result[-1]
        if item["text"] == prev["text"] and item["speaker"] == prev["speaker"]:
            # 重複 → 先行セグメントのendを延長して吸収
            prev["end"] = max(prev["end"], item["end"])
            continue
        result.append(item)
    return result


def _build_prompt(num_speakers: int, anime_title: str) -> str:
    """
    構造化プロンプトを構築。
    論文の知見に基づき、Role → Task → Context → Output Schema → Rules → Boundaries の順で構成。
    """

    # --- セクション1: ロール定義 ---
    role = "あなたはプロのアニメ音声書き起こしスペシャリストです。日本語アニメの音声を聞き取り、各セリフを正確に文字起こしし、話者を識別する専門家です。"

    # --- セクション2: タスク定義 ---
    task = "添付された音声ファイルを聞き、会話セリフのみを文字起こししてください。各セリフについて、ミリ秒精度のタイムスタンプと話者の識別を行います。"

    # --- セクション3: コンテキスト ---
    context_parts = ["この音声はアニメエピソードの音声トラックです。"]
    if anime_title:
        context_parts.append(f'作品名は「{anime_title}」です。あなたの知識に基づいて、声質・話し方・セリフ内容からキャラクター名を特定してください。特定できた話者にはキャラクター名（例: "橘あきら", "近藤正己"）を、特定できない話者には SPEAKER_01, SPEAKER_02 等の連番IDを割り当ててください。')
    else:
        context_parts.append("話者には SPEAKER_01, SPEAKER_02 等の連番IDを割り当ててください。同一人物には必ず同じIDを一貫して使用してください。")
    if num_speakers > 0:
        context_parts.append(f"このエピソードには約{num_speakers}人の話者が登場します。")
    context = "\n".join(context_parts)

    # --- セクション4: 出力スキーマ ---
    output_schema = """出力形式: JSON配列。各要素は以下のフィールドを持ちます:
- "start": セリフ開始時刻（秒、小数点以下3桁 = ミリ秒精度）
- "end": セリフ終了時刻（秒、小数点以下3桁 = ミリ秒精度）
- "speaker": 話者名またはSPEAKER_XX
- "text": セリフ本文（日本語テキスト）

出力例:
[
  {"start": 65.320, "end": 67.890, "speaker": "SPEAKER_01", "text": "おはようございます。"},
  {"start": 68.100, "end": 69.450, "speaker": "SPEAKER_02", "text": "うん、おはよう。"},
  {"start": 70.200, "end": 73.680, "speaker": "SPEAKER_01", "text": "今日はいい天気ですね。"}
]"""

    # --- セクション5: 遵守ルール ---
    rules = """遵守ルール:
1. タイムスタンプは音声中の実際の発話位置を秒単位（小数点以下3桁）で正確に記録すること。分単位ではなく秒単位です。例: 音声開始から1分5秒320ミリ秒の位置 → "start": 65.320
2. 句読点（。、？！）はセリフの末尾に配置すること。セリフの先頭に句読点を置かないこと
3. 短い相づち（「うん」「ああ」「はい」「えっ」等）も独立したセリフとして記録すること
4. 同一話者の連続発話でも、間（ま）がある場合は別セグメントに分割すること
5. 話者IDは一貫性を保つこと — 同じ声の人物に異なるIDを割り当てないこと
6. 聞き取れた内容のみを書き起こすこと — 推測や補完をしないこと"""

    # --- セクション6: 境界制御（除外対象の明示） ---
    boundaries = """除外対象（以下は出力に含めないこと）:
- オープニング曲・エンディング曲の歌詞
- BGM・効果音・環境音
- 無音区間
- 歌唱パート（キャラクターが歌っている場合も除外）
- ナレーションでないモノローグ以外の非セリフ音声

品質チェック（出力前に自己検証すること）:
- タイムスタンプが時系列順に並んでいるか？
- 同一テキストが連続して繰り返されていないか？
- startの値がendの値より小さいか？
- 全てのタイムスタンプが秒単位（分単位ではない）か？"""

    return f"""{role}

【タスク】
{task}

【コンテキスト】
{context}

【出力形式】
{output_schema}

【ルール】
{rules}

【除外対象と品質チェック】
{boundaries}"""


def _build_refinement_prompt(draft_data: list, anime_title: str) -> str:
    """ローカルパイプライン出力をGeminiで校正するためのプロンプトを構築"""

    role = "あなたはプロの日本語テキスト校正者です。音声認識ソフトの出力を、実際の音声と照合して修正する専門家です。"

    task = "以下の「下書き」は音声認識ソフト（Whisper）が自動生成した文字起こしです。添付の音声を聴きながら、テキストの誤りを修正してください。"

    # 話者特定（作品名あり）
    speaker_section = ""
    if anime_title:
        speaker_section = f"""
【話者特定】
この音声はアニメ「{anime_title}」のエピソードです。
speakerフィールドの "SPEAKER_XX" を、あなたの知識と声質・セリフ内容から実際のキャラクター名に置き換えてください。
特定できない話者はそのまま SPEAKER_XX としてください。"""

    rules = """【修正対象】
- 漢字変換ミス（例: 音声では「掃除」なのに「総辞」と誤変換）
- 聞き取りミス（音声と異なるテキスト）
- 句読点の位置修正（句読点はセリフ末尾に配置）
- 不自然な日本語表現の修正

【絶対に変更しないこと】
- start と end の値（ローカル解析の正確なタイムスタンプ）
- セグメントの追加・削除・分割・統合は禁止
- 入力と同じセグメント数を出力すること"""

    draft_json = json.dumps(draft_data, ensure_ascii=False, separators=(',', ':'))

    return f"""{role}

【タスク】
{task}
{speaker_section}

{rules}

【下書き（{len(draft_data)}セグメント）】
{draft_json}

【出力形式】
入力と全く同じ構造のJSON配列で出力してください。セグメント数は入力と同じ{len(draft_data)}個にしてください。textとspeakerのみ修正し、startとendはそのまま返してください。"""


def refine_with_gemini(video_path: str, draft_data: list, gemini_api_key: str, anime_title: str = ""):
    """
    ローカルパイプライン(Whisper+pyannote)の出力をGemini 2.5 Flashで校正する。
    - テキストの誤字・漢字変換ミスを修正
    - anime_titleが指定されていればキャラ名を特定
    - タイムスタンプはローカルの値を維持
    戻り値: 校正済みのmerged_data（同じ形式）
    """
    from google import genai
    from google.genai import types

    audio_path = video_path + ".gemini.mp3"
    uploaded_file = None
    client = None
    try:
        _extract_audio_mp3(video_path, audio_path)

        client = genai.Client(api_key=gemini_api_key)

        log("[Gemini校正] 音声ファイルをアップロード中...")
        uploaded_file = client.files.upload(
            file=audio_path,
            config=types.UploadFileConfig(mime_type="audio/mpeg")
        )

        while uploaded_file.state == "PROCESSING":
            log("[Gemini校正] ファイル処理中...")
            time.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)

        if uploaded_file.state == "FAILED":
            raise RuntimeError(f"Geminiファイルアップロード失敗: {uploaded_file.state}")

        log("[Gemini校正] アップロード完了。校正を開始...")

        prompt = _build_refinement_prompt(draft_data, anime_title)
        if anime_title:
            log(f"[Gemini校正] 作品名ヒント: {anime_title}")

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, uploaded_file],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=65536,
            )
        )

        response_text = response.text.strip()

        if response_text.startswith("```"):
            response_text = response_text.split("\n", 1)[1]
            response_text = response_text.rsplit("```", 1)[0].strip()

        try:
            refined = json.loads(response_text)
        except json.JSONDecodeError:
            log("[Gemini校正] JSON不完全 — 修復を試行...")
            response_text = _repair_truncated_json(response_text)
            refined = json.loads(response_text)

        # Geminiが返したセグメント数がローカルと一致するか確認
        if len(refined) == len(draft_data):
            # タイムスタンプをローカルの値で強制上書き（Geminiが勝手に変えた場合の安全弁）
            for i, item in enumerate(refined):
                item["start"] = draft_data[i]["start"]
                item["end"] = draft_data[i]["end"]
                item["text"] = _fix_punctuation(str(item.get("text", "")).strip())
                item["speaker"] = str(item.get("speaker", draft_data[i]["speaker"]))
            log(f"[Gemini校正] 完了 — {len(refined)} セグメント校正済み")
            return refined
        else:
            # セグメント数が変わった場合：Geminiのテキスト修正だけ取り込む（位置マッチング）
            log(f"[Gemini校正] セグメント数不一致（ローカル:{len(draft_data)} / Gemini:{len(refined)}）— テキストのみマージ")
            refined_by_time = {(round(float(r.get("start", 0)), 3), round(float(r.get("end", 0)), 3)): r for r in refined}
            for item in draft_data:
                key = (item["start"], item["end"])
                if key in refined_by_time:
                    r = refined_by_time[key]
                    corrected_text = _fix_punctuation(str(r.get("text", "")).strip())
                    if corrected_text:
                        item["text"] = corrected_text
                    if anime_title and not str(r.get("speaker", "")).startswith("SPEAKER_"):
                        item["speaker"] = str(r["speaker"])
            log(f"[Gemini校正] テキストマージ完了")
            return draft_data

    except Exception as e:
        log(f"[Gemini校正] エラー発生（ローカル結果をそのまま使用）: {type(e).__name__}: {e}")
        import traceback
        log(traceback.format_exc())
        return draft_data  # エラー時はローカル結果をそのまま返す
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)
            log(f"[クリーンアップ] 中間ファイル削除: {audio_path}")
        if uploaded_file and client:
            try:
                client.files.delete(name=uploaded_file.name)
                log("[クリーンアップ] Geminiアップロードファイル削除")
            except Exception:
                pass


def run_gemini_pipeline(video_path: str, gemini_api_key: str, num_speakers: int = 0, anime_title: str = "", progress_callback=None):
    """
    Gemini 2.5 Flash APIで文字起こし+話者分離を一括処理。
    anime_title が指定された場合、キャラクター名での話者特定を試みる。
    戻り値: (merged_data, name_candidates) — audio_pipeline.run_pipeline() と同じ形式
    """
    from google import genai
    from google.genai import types

    def notify(step, message):
        log(message)
        if progress_callback:
            progress_callback(step, 3, message)

    audio_path = video_path + ".gemini.mp3"
    uploaded_file = None
    client = None
    try:
        # --- ステップ1: 音声抽出 ---
        notify(1, "📦 音声を抽出中...")
        _extract_audio_mp3(video_path, audio_path)

        # --- ステップ2: Gemini API呼び出し ---
        notify(2, "🤖 Gemini 2.5 Flash で解析中...")
        client = genai.Client(api_key=gemini_api_key)

        # 音声ファイルをアップロード
        log("[Gemini] 音声ファイルをアップロード中...")
        uploaded_file = client.files.upload(
            file=audio_path,
            config=types.UploadFileConfig(mime_type="audio/mpeg")
        )

        # ファイル処理完了を待機
        while uploaded_file.state == "PROCESSING":
            log("[Gemini] ファイル処理中...")
            time.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)

        if uploaded_file.state == "FAILED":
            raise RuntimeError(f"Geminiファイルアップロード失敗: {uploaded_file.state}")

        log("[Gemini] アップロード完了。解析を開始...")

        # 構造化プロンプト構築
        prompt = _build_prompt(num_speakers, anime_title)
        if anime_title:
            log(f"[Gemini] 作品名ヒント: {anime_title}")

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, uploaded_file],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=65536,
            )
        )

        # --- ステップ3: レスポンス解析+後処理 ---
        notify(3, "📝 結果を処理中...")
        response_text = response.text.strip()

        # マークダウンコードブロックの除去（念のため）
        if response_text.startswith("```"):
            response_text = response_text.split("\n", 1)[1]
            response_text = response_text.rsplit("```", 1)[0].strip()

        try:
            merged_data = json.loads(response_text)
        except json.JSONDecodeError:
            log("[Gemini] JSON不完全 — 出力が途中で切れた可能性あり。修復を試行...")
            response_text = _repair_truncated_json(response_text)
            merged_data = json.loads(response_text)
            log(f"[Gemini] JSON修復成功（切れる前までの {len(merged_data)} セグメントを使用）")

        # --- 後処理パイプライン ---
        raw_count = len(merged_data)

        # 1. データ形式の正規化（ミリ秒精度 = 小数点以下3桁）
        for item in merged_data:
            item["start"] = round(float(item.get("start", 0)), 3)
            item["end"] = round(float(item.get("end", 0)), 3)
            item["speaker"] = str(item.get("speaker", "UNKNOWN"))
            item["text"] = str(item.get("text", "")).strip()

        # 2. 句読点位置の修正（先頭の。？！を除去）
        for item in merged_data:
            item["text"] = _fix_punctuation(item["text"])

        # 3. 空テキストを除去
        merged_data = [item for item in merged_data if item["text"]]

        # 4. 同一テキスト+同一話者の連続重複を除去（ハルシネーション対策）
        merged_data = _deduplicate_consecutive(merged_data)

        # 5. タイムスタンプ時系列順ソート
        merged_data.sort(key=lambda x: x["start"])

        dedup_removed = raw_count - len(merged_data)
        if dedup_removed > 0:
            log(f"[後処理] {dedup_removed} 件のセグメントを除去（空テキスト・重複）")

        # 名前候補を抽出
        name_candidates = _extract_name_candidates(merged_data)

        speakers = set(item["speaker"] for item in merged_data)
        log(f"[Gemini] 完了 — {len(merged_data)} セグメント、話者数: {len(speakers)}")
        log(f"[名前候補] {name_candidates}")

        return merged_data, name_candidates

    except json.JSONDecodeError as e:
        log(f"[ERROR] GeminiレスポンスのJSON解析に失敗: {e}")
        log(f"[ERROR] レスポンス内容: {response_text[:500] if 'response_text' in dir() else '(取得前にエラー)'}")
        raise RuntimeError(f"Geminiの応答をJSONとして解析できませんでした: {e}")
    except Exception as e:
        log(f"[FATAL ERROR] Geminiパイプラインでクラッシュ: {type(e).__name__}: {e}")
        import traceback
        log(traceback.format_exc())
        raise
    finally:
        # 中間ファイル削除
        if os.path.exists(audio_path):
            os.remove(audio_path)
            log(f"[クリーンアップ] 中間ファイル削除: {audio_path}")
        # アップロードファイル削除
        if uploaded_file and client:
            try:
                client.files.delete(name=uploaded_file.name)
                log("[クリーンアップ] Geminiアップロードファイル削除")
            except Exception:
                pass
