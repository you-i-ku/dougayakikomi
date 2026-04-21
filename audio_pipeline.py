import os
import sys
import subprocess
import logging
import torch
import numpy as np

# ターミナルにログを出力する設定
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

def log(msg):
    """ログ出力 + 即座にflush（クラッシュ前にログを確実に表示）"""
    logger.info(msg)
    sys.stdout.flush()

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# PyTorch 2.6 互換性パッチ:
# torch.load() のデフォルトが weights_only=True に変わり、
# pyannote/lightning のチェックポイント読み込みが失敗するため、
# weights_only=False を強制する（HuggingFace公式モデルなので安全）
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# Numpy 2.0 互換性パッチ:
# pyannote.audio 3.1.1 内部で numpy<2.0.0 の機能（np.NaN, np.NAN）が呼び出されるため、ここで偽装する
if not hasattr(np, 'NaN'):
    np.NaN = np.nan
if not hasattr(np, 'NAN'):
    np.NAN = np.nan

# --- Windows向けハック ---
# ctranslate2 (faster-whisperのコア) がPyTorchに含まれるCUDA 11系のDLLを見つけられるようにする
if os.name == 'nt':
    try:
        torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.exists(torch_lib_dir):
            os.add_dll_directory(torch_lib_dir)
    except Exception:
        pass

import imageio_ffmpeg
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline

def get_ffmpeg_path():
    """imageio-ffmpegが提供するローカルのffmpeg実行ファイルのパスを取得"""
    return imageio_ffmpeg.get_ffmpeg_exe()

def extract_audio(video_path: str, output_audio_path: str):
    """動画から16kHz, モノラルのWAV音声を抽出する (pyannote推奨設定)"""
    log("[音声抽出] FFmpegで音声を抽出しています...")
    ffmpeg_exe = get_ffmpeg_path()
    command = [
        ffmpeg_exe,
        "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        output_audio_path
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log("[音声抽出] 完了")
    return output_audio_path
# ctranslate2/pyannoteのデストラクタがsegfaultを起こす可能性があるため、
# モデル参照をグローバルに保持してデストラクタを絶対に呼ばせない
_kept_whisper_ref = None
_kept_diarize_ref = None

def transcribe_audio(audio_path: str, hf_token: str, audio_settings: dict = None):
    """
    Whisper large-v3 を使って音声から文字とタイムスタンプを抽出。
    公式の CTranslate2 形式モデルを使用します。
    """
    if audio_settings is None:
        audio_settings = {}
    global _kept_whisper_ref
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_size = "large-v3"

    log(f"[文字起こし] Whisper {model_size} モデルをロード中... (device={device})")
    log("[文字起こし] 初回はモデルのダウンロードが発生します")
    
    # 認証情報をセット（公式モデルがパブリックでも、念のためトークンを適用）
    if hf_token:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

    # faster-whisper (CTranslate2) 形式でロード
    model = WhisperModel(
        model_size, 
        device=device, 
        compute_type="float16" if device == "cuda" else "int8"
    )

    log("[文字起こし] モデルロード完了。文字起こしを開始...")
    
    # UIから渡された設定値を適用（フォールバック値はapp.pyのデフォルトと一致させる）
    vad_th = audio_settings.get("vad_threshold", 0.25)
    vad_silence = audio_settings.get("vad_min_silence_ms", 300)
    vad_speech = audio_settings.get("vad_min_speech_ms", 100)
    vad_pad = audio_settings.get("vad_speech_pad_ms", 500)
    ns_threshold = audio_settings.get("no_speech_threshold", 0.3)

    log(f"[文字起こし] パラメータ: VAD閾値={vad_th}, 無音={vad_silence}ms, 発話={vad_speech}ms, パディング={vad_pad}ms, 非音声閾値={ns_threshold}")

    segments, info = model.transcribe(
        audio_path,
        language="ja",
        beam_size=5,
        initial_prompt="こんにちは。本日の動画の文字起こしを開始します。句読点を適切に使い、自然な日本語で出力してください。",
        vad_filter=True,
        vad_parameters=dict(
            threshold=vad_th,
            min_silence_duration_ms=vad_silence,
            min_speech_duration_ms=vad_speech,
            speech_pad_ms=vad_pad,
        ),
        no_speech_threshold=ns_threshold,
        compression_ratio_threshold=None,
        log_prob_threshold=None,
        condition_on_previous_text=False
    )
    
    ns_skip = audio_settings.get("no_speech_skip", 0.6)
    results = []
    skipped_music = 0
    for segment in segments:
        # no_speech_prob がスキップ閾値を超えるセグメントを除外
        if segment.no_speech_prob > ns_skip:
            skipped_music += 1
            continue
        text = segment.text.strip()
        if not text:
            continue
        results.append({
            "start": segment.start,
            "end": segment.end,
            "text": text
        })
        # 進捗をターミナルに表示
        if len(results) % 10 == 0:
            log(f"[文字起こし] {len(results)} セグメント処理済み...")
    if skipped_music > 0:
        log(f"[文字起こし] 非音声セグメント {skipped_music} 件をスキップ（音楽・効果音）")
    
    log(f"[文字起こし] 完了 — 合計 {len(results)} セグメント")
    
    # ⚠️ ctranslate2 (faster-whisper内部) のモデル破棄はsegfaultを引き起こすため、
    # グローバル変数に保持してプロセス終了まで参照を維持する（デストラクタを呼ばせない）
    log("[メモリ] Whisperモデルをグローバル保持（segfault回避）。CUDA cacheのみクリア...")
    _kept_whisper_ref = model
    if device == "cuda":
        torch.cuda.empty_cache()
    log("[メモリ] 完了")
        
    return results

def diarize_audio(audio_path: str, hf_token: str, num_speakers: int = 0):
    """
    pyannote.audioを使って話者分離を行う。
    num_speakers > 0 の場合は話者数を固定して精度を向上させる。
    """
    global _kept_diarize_ref

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log(f"[話者分離] pyannote モデルをロード中... (device={device})")
    log("[話者分離] 初回はモデルのダウンロードが発生します")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token
    )
    pipeline.to(device)
    log("[話者分離] モデルロード完了。話者分離を開始...")

    if num_speakers > 0:
        log(f"[話者分離] 話者数固定モード: {num_speakers}人")
        diarization = pipeline(audio_path, num_speakers=num_speakers)
    else:
        diarization = pipeline(audio_path)
    log("[話者分離] 推論完了。結果を収集中...")
    
    results = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        results.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker
        })
    
    log(f"[話者分離] 完了 — {len(results)} 区間、話者数: {len(set(r['speaker'] for r in results))}")
        
    # ⚠️ pyannoteモデルもデストラクタでsegfaultの可能性があるため、
    # Whisperと同じくグローバル変数に保持してプロセス終了まで参照を維持する
    log("[メモリ] pyannoteモデルをグローバル保持（segfault回避）。CUDA cacheのみクリア...")
    _kept_diarize_ref = pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log("[メモリ] 完了")
        
    return results

def merge_transcription_and_diarization(transcripts, diarizations):
    """
    文字起こしの各セグメントに対して、最も時間が重なっている話者を割り当てる。
    """
    merged_results = []
    for t in transcripts:
        t_start = t["start"]
        t_end = t["end"]
        t_mid = (t_start + t_end) / 2.0
        
        # この文字起こし区間に最も含まれている（または中間点を含む）話者を探す
        assigned_speaker = "UNKNOWN"
        for d in diarizations:
            if d["start"] <= t_mid <= d["end"]:
                assigned_speaker = d["speaker"]
                break
        
        # 中間点で見つからなかった場合は、重なり幅が一番大きいものを探すフォールバック
        if assigned_speaker == "UNKNOWN":
            max_overlap = 0
            for d in diarizations:
                overlap = max(0, min(t_end, d["end"]) - max(t_start, d["start"]))
                if overlap > max_overlap:
                    max_overlap = overlap
                    assigned_speaker = d["speaker"]
                    
        merged_results.append({
            "start": round(t_start, 2),
            "end": round(t_end, 2),
            "speaker": assigned_speaker,
            "text": t["text"]
        })
        
    return merged_results

def extract_audio_for_demucs(video_path: str, output_audio_path: str) -> str:
    """Demucs用に44100Hz, ステレオWAVを抽出（高品質分離のため）"""
    log("[音声抽出(Demucs用)] FFmpegで44kHzステレオ音声を抽出しています...")
    ffmpeg_exe = get_ffmpeg_path()
    command = [
        ffmpeg_exe, "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
        output_audio_path
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log("[音声抽出(Demucs用)] 完了")
    return output_audio_path


def separate_vocals(audio_44k_path: str, output_16k_mono_path: str) -> str:
    """
    Demucsをsubprocessで実行してボーカルを分離。
    subprocess実行でVRAMが自動解放される。
    出力を16kHzモノラルに変換してWhisper/pyannote用に準備。
    """
    import tempfile
    import shutil
    from pathlib import Path

    temp_dir = tempfile.mkdtemp()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"[Demucs] ボーカル分離を開始... (device={device})")
    log("[Demucs] 初回はモデルのダウンロードが発生します")
    try:
        subprocess.run([
            sys.executable, "-m", "demucs",
            "--two-stems", "vocals",
            "--out", temp_dir,
            "--device", device,
            audio_44k_path
        ], check=True, stderr=subprocess.PIPE)

        stem_name = Path(audio_44k_path).stem
        vocals_path = os.path.join(temp_dir, "htdemucs", stem_name, "vocals.wav")

        log("[Demucs] 分離完了。16kHzモノラルに変換中...")
        ffmpeg_exe = get_ffmpeg_path()
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", vocals_path,
             "-ar", "16000", "-ac", "1", output_16k_mono_path],
            check=True, stderr=subprocess.DEVNULL
        )
        log("[Demucs] 変換完了")
        return output_16k_mono_path
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def classify_speech_segments(audio_path: str) -> list:
    """
    inaSpeechSegmenterで音声を speech/music/noise に分類。
    戻り値: [(label, start, end), ...] のリスト
    label は 'speech', 'music', 'noise', 'noEnergy' のいずれか
    """
    from inaSpeechSegmenter import Segmenter

    log("[音声分類] inaSpeechSegmenterで音声/音楽を分類中...")
    seg = Segmenter(vad_engine='smn', detect_gender=False)
    result = seg(audio_path)

    # 分類結果をログに出力
    speech_total = sum(end - start for label, start, end in result if label == 'speech')
    music_total = sum(end - start for label, start, end in result if label == 'music')
    noise_total = sum(end - start for label, start, end in result if label in ('noise', 'noEnergy'))
    log(f"[音声分類] 完了 — speech: {speech_total:.1f}秒, music: {music_total:.1f}秒, noise/silence: {noise_total:.1f}秒")

    # 各区間の詳細をログ出力（デバッグ用）
    for label, start, end in result:
        log(f"  [{label:>10}] {start:7.2f}s ~ {end:7.2f}s ({end-start:.1f}s)")

    return result


def filter_segments_by_speech(transcripts: list, speech_classifications: list) -> list:
    """
    inaSpeechSegmenterの分類結果を使って、music区間に該当するWhisperセグメントを除外する。
    セグメントの中間点がspeech区間に含まれているかで判定。
    """
    speech_regions = [(start, end) for label, start, end in speech_classifications if label == 'speech']

    def is_in_speech(t_start, t_end):
        mid = (t_start + t_end) / 2.0
        for s_start, s_end in speech_regions:
            if s_start <= mid <= s_end:
                return True
        return False

    filtered = []
    removed = 0
    for t in transcripts:
        if is_in_speech(t["start"], t["end"]):
            filtered.append(t)
        else:
            removed += 1
            log(f"  [除外] {t['start']:.2f}s~{t['end']:.2f}s: {t['text'][:30]}")

    log(f"[音声フィルタ] {removed} セグメントを除外（music/noise区間）、{len(filtered)} セグメント残存")
    return filtered


def extract_name_candidates(transcripts: list) -> list:
    """
    文字起こし結果から人名候補を抽出（「〜さん」「〜ちゃん」等のパターン）。
    2回以上出現した名前を出現頻度順で返す。
    """
    import re
    pattern = r'([ァ-ヶーぁ-ん一-龥々]{1,8})(さん|ちゃん|くん|先輩|先生|さま|様)'
    name_counts = {}
    for t in transcripts:
        for name, _ in re.findall(pattern, t["text"]):
            name_counts[name] = name_counts.get(name, 0) + 1
    return [n for n, c in sorted(name_counts.items(), key=lambda x: -x[1]) if c >= 2]


def run_pipeline(video_path: str, hf_token: str, num_speakers: int = 0, use_speech_filter: bool = False, audio_settings: dict = None, progress_callback=None):
    """
    全行程を通して (merged_data, name_candidates) のタプルを返す処理。
    use_speech_filter: True の場合、inaSpeechSegmenterで音声/音楽を分類し、
                       music区間のセグメントを除外する。
    audio_settings: 音声処理・Whisperパラメータの辞書
    progress_callback: (step, total_steps, message) を受け取るコールバック関数
    """
    if audio_settings is None:
        audio_settings = {}
    total = 6 if use_speech_filter else 5

    def notify(step, message):
        log(message)
        if progress_callback:
            progress_callback(step, total, message)

    audio_44k = video_path + ".44k.wav"
    audio_16k = video_path + ".vocals.wav"
    try:
        notify(1, "📦 Demucs用音声を抽出中...")
        extract_audio_for_demucs(video_path, audio_44k)

        notify(2, "🎵 BGM・効果音を分離中... (初回はモデルDLが発生します)")
        separate_vocals(audio_44k, audio_16k)
        os.remove(audio_44k)
        log(f"[クリーンアップ] 中間ファイル削除: {audio_44k}")

        # inaSpeechSegmenter（ONの場合のみ）
        speech_classifications = None
        if use_speech_filter:
            notify(3, "🔎 音声/音楽を分類中... (inaSpeechSegmenter)")
            speech_classifications = classify_speech_segments(audio_16k)
            whisper_step = 4
            diarize_step = 5
            merge_step = 6
        else:
            whisper_step = 3
            diarize_step = 4
            merge_step = 5

        notify(whisper_step, "🎤 文字起こし中... (初回はモデルDLのため数分かかります)")
        transcripts = transcribe_audio(audio_16k, hf_token, audio_settings=audio_settings)
        log(f"[DEBUG] transcribe_audio 完了。{len(transcripts)}件のセグメント")

        # 音声フィルタ適用（ONの場合のみ）
        if speech_classifications is not None:
            transcripts = filter_segments_by_speech(transcripts, speech_classifications)

        name_candidates = extract_name_candidates(transcripts)
        log(f"[名前候補] {name_candidates}")

        notify(diarize_step, "🗣️ 話者分離中... (初回はモデルDLのため数分かかります)")
        diarizations = diarize_audio(audio_16k, hf_token, num_speakers)
        log(f"[DEBUG] diarize_audio 完了。{len(diarizations)}件")

        notify(merge_step, "🔗 結果を統合中...")
        merged = merge_transcription_and_diarization(transcripts, diarizations)

        if os.path.exists(audio_16k):
            os.remove(audio_16k)
            log(f"[クリーンアップ] 中間ファイル削除: {audio_16k}")

        return merged, name_candidates
    except Exception as e:
        log(f"[FATAL ERROR] パイプラインでクラッシュ: {type(e).__name__}: {e}")
        log(f"[デバッグ] 中間ファイルを保持: {audio_44k}, {audio_16k}")
        import traceback
        log(traceback.format_exc())
        raise
