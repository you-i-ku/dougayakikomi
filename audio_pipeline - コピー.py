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

def transcribe_audio(audio_path: str):
    """
    faster-whisperを使って音声から文字とタイムスタンプを抽出。
    VRAM 6GB環境に配慮して、compute_type="float16"でロードします。
    """
    global _kept_whisper_ref
    
    # CUDAが利用可能ならGPU、そうでなければCPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # base や small モデルをデフォルトに推奨（VRAM節約のため）
    model_size = "small" # 高精度が必要な場合は medium や large-v3 を設定
    
    log(f"[文字起こし] Whisper {model_size} モデルをロード中... (device={device})")
    log("[文字起こし] 初回はモデルのダウンロードが発生します（数百MB）")
    # 実行時にモデルをメモリにロード
    model = WhisperModel(model_size, device=device, compute_type="float16" if device == "cuda" else "int8")
    log("[文字起こし] モデルロード完了。文字起こしを開始...")
    
    segments, info = model.transcribe(audio_path, language="ja", beam_size=5)
    
    results = []
    for segment in segments:
        results.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip()
        })
        # 進捗をターミナルに表示
        if len(results) % 10 == 0:
            log(f"[文字起こし] {len(results)} セグメント処理済み...")
    
    log(f"[文字起こし] 完了 — 合計 {len(results)} セグメント")
    
    # ⚠️ ctranslate2 (faster-whisper内部) のモデル破棄はsegfaultを引き起こすため、
    # グローバル変数に保持してプロセス終了まで参照を維持する（デストラクタを呼ばせない）
    log("[メモリ] Whisperモデルをグローバル保持（segfault回避）。CUDA cacheのみクリア...")
    _kept_whisper_ref = model
    if device == "cuda":
        torch.cuda.empty_cache()
    log("[メモリ] 完了")
        
    return results

def diarize_audio(audio_path: str, hf_token: str):
    """
    pyannote.audioを使って話者分離を行う。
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

def run_pipeline(video_path: str, hf_token: str, progress_callback=None):
    """
    全行程を通して中間辞書リストを返す処理
    progress_callback: (step, total_steps, message) を受け取るコールバック関数
    """
    def notify(step, message):
        log(message)
        if progress_callback:
            progress_callback(step, 4, message)

    audio_path = video_path + ".wav"
    try:
        notify(1, "📦 動画から音声を抽出中...")
        extract_audio(video_path, audio_path)
        notify(1, "✅ 音声抽出 完了")

        notify(2, "🎤 文字起こし中... (初回はモデルDLのため数分かかります)")
        log("[DEBUG] transcribe_audio 呼び出し開始")
        transcripts = transcribe_audio(audio_path)
        log(f"[DEBUG] transcribe_audio 完了。{len(transcripts)}件のセグメント")
        notify(2, "✅ 文字起こし 完了")

        log("[DEBUG] 話者分離ステップに移行...")
        notify(3, "🗣️ 話者分離中... (初回はモデルDLのため数分かかります)")
        log("[DEBUG] diarize_audio 呼び出し開始")
        diarizations = diarize_audio(audio_path, hf_token)
        log(f"[DEBUG] diarize_audio 完了。{len(diarizations)}件")
        notify(3, "✅ 話者分離 完了")

        notify(4, "🔗 結果を統合中...")
        merged = merge_transcription_and_diarization(transcripts, diarizations)
        notify(4, "✅ 統合処理 完了")

        # 処理成功時のみ中間wavファイルを削除（エラー時はデバッグ用に残す）
        if os.path.exists(audio_path):
            os.remove(audio_path)
            log(f"[クリーンアップ] 中間ファイル削除: {audio_path}")

        return merged
    except BaseException as e:
        log(f"[FATAL ERROR] パイプラインでクラッシュ: {type(e).__name__}: {e}")
        log(f"[デバッグ] 中間wavファイルを保持: {audio_path}")
        import traceback
        log(traceback.format_exc())
        raise
