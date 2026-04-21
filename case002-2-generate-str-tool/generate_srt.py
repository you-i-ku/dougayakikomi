import os
import subprocess
from pathlib import Path
from datetime import datetime
import whisperx
import torch

# ==========================================
# 設定
# ==========================================
INPUT_DIR = "input"
OUTPUT_DIR = "output"
SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

# ==========================================
# プレースホルダー関数
# ==========================================
def preprocess_audio(audio_path: Path) -> Path:
    """
    [プレースホルダー] 音響前処理
    全体の音量正規化（ノーマライズ）などを行う場合はここに実装します。
    ※VAD（無音カット）はWhisperX内部で行われるため不要です。
    """
    print(f"[{audio_path.name}] (プレースホルダー) 前処理をスキップします。")
    return audio_path

def separate_bgm(audio_path: Path) -> Path:
    """
    [プレースホルダー] 歌・BGM分離 (Demucs/Spleeter等)
    BGMや歌が被っていて認識精度が落ちる場合、ここでボーカルのみを抽出した
    wavファイルのパスを返すように実装します。
    """
    print(f"[{audio_path.name}] (プレースホルダー) 音源分離をスキップします。")
    return audio_path

def postprocess_srt(srt_path: Path):
    """
    [プレースホルダー] 字幕の後処理
    SRTファイル出力後、特定のアニメ用語や固有名詞を一括置換したり、
    不要な記号を削除する場合はここに実装します。
    """
    pass

# ==========================================
# メイン処理
# ==========================================
def setup_dirs():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_audio(video_path: Path, temp_audio_path: Path):
    """ 動画からFFmpegを用いて音声を 16kHz モノラル で抽出 """
    print(f"[{video_path.name}] 動画から音声を抽出中...")
    command = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", str(temp_audio_path)
    ]
    # ffmpegのログは煩雑なため非表示にして実行
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def save_srt(result, output_path: Path):
    """ WhisperXの結果をSRT形式で保存 """
    from whisperx.utils import get_writer
    
    # whisperx の writer は output_dir と options を受け取ります
    writer = get_writer("srt", str(output_path.parent))
    
    # writerを直接呼び出す際、ファイル名推論用の疑似パス（拡張子なし）を渡す必要があります
    options = {"highlight_words": False, "max_line_width": None, "max_line_count": None}
    pseudo_path = str(output_path.with_suffix(''))
    
    writer(result, pseudo_path, options)

def process_video(video_path: Path, asr_model, device: str):
    print(f"==================================================")
    print(f"処理開始: {video_path.name}")
    print(f"==================================================")
    
    # 一時ファイルと出力パスの定義
    temp_wav_path = video_path.with_suffix('.wav')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_srt_path = Path(OUTPUT_DIR) / f"{video_path.stem}_{timestamp}.srt"
    
    try:
        # 1. 音声抽出 (FFmpeg)
        extract_audio(video_path, temp_wav_path)
        
        # 2. 前処理 (Placeholder)
        processed_audio = preprocess_audio(temp_wav_path)
        
        # 3. 音源分離 (Placeholder)
        vocal_audio = separate_bgm(processed_audio)
        
        # 4. WhisperX パイプライン
        print(f"[{video_path.name}] 音声ファイルをロード中...")
        audio = whisperx.load_audio(str(vocal_audio))
        
        print(f"[{video_path.name}] 文字起こし (ASR & VAD) 実行中...")
        result = asr_model.transcribe(audio, batch_size=4, language="ja")
        
        print(f"[{video_path.name}] Forced Alignment (完了時刻補正) 実行中...")
        model_a, metadata = whisperx.load_align_model(language_code="ja", device=device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
        
        # alignを実行すると結果からlanguageキーが消えるため、SRT出力用に復元
        result["language"] = "ja"
        
        # ※ pyannote 等での話者分離 (Diarization) が必要な場合は、ここで実行して result をマージします
        
        # 5. SRT出力
        print(f"[{video_path.name}] SRTファイル出力中...")
        save_srt(result, output_srt_path)
        
        # 6. 後処理 (Placeholder)
        postprocess_srt(output_srt_path)
        
        print(f"[{video_path.name}] 完了！ -> {output_srt_path}")
        
    except Exception as e:
        print(f"[エラー] {video_path.name} の処理中にエラーが発生しました:\n{e}")
        
    finally:
        # 一時wavファイルのクリーンアップ
        if temp_wav_path.exists():
            temp_wav_path.unlink()

def main():
    setup_dirs()
    
    # 入力動画リストの取得
    input_files = [p for p in Path(INPUT_DIR).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    
    if not input_files:
        print(f"[{INPUT_DIR}] フォルダ内に対象の動画ファイルが見つかりません。")
        print(f"対応拡張子: {', '.join(SUPPORTED_EXTENSIONS)}")
        return
        
    print(f"検出された動画ファイル数: {len(input_files)}")
    
    # デバイス設定 (CUDAが使えるならGPU、無理ならCPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # CPU時はint8で軽量化、GPU時はfloat16で最高速
    compute_type = "float16" if device == "cuda" else "int8"
    
    print(f"\nWhisperXモデル(large-v3, {compute_type}) をロードしています... (数分かかる場合があります)")
    print(f"利用デバイス: {device.upper()}")
    asr_model = whisperx.load_model("large-v3", device, compute_type=compute_type)
    
    for video_path in input_files:
        process_video(video_path, asr_model, device)
        
    print("\n全ての処理が完了しました。")

if __name__ == "__main__":
    main()
