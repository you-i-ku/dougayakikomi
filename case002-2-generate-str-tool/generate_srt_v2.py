import os
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
import whisperx
from whisperx.diarize import DiarizationPipeline
import torch
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 設定
# ==========================================
INPUT_DIR = "input"
OUTPUT_DIR = "output"
SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

# セリフ分割の閾値（秒）: この秒数以上の無音があれば別セリフとして分割
SILENCE_THRESHOLD = 0.5

# 最小セリフ文字数: これ以下のセリフはゴミとして前後に吸収
MIN_TEXT_LENGTH = 2

# ==========================================
# 前処理関数
# ==========================================
def preprocess_audio(audio_path: Path) -> Path:
    """
    [プレースホルダー] 音響前処理
    """
    print(f"[{audio_path.name}] (プレースホルダー) 前処理をスキップします。")
    return audio_path

def separate_bgm(audio_path: Path) -> Path:
    """
    Demucsを用いて楽曲成分(BGM)を除去し、ボーカル成分のみを抽出します。
    """
    print(f"[{audio_path.name}] Demucsで音源分離(BGM除去)を実行中... (数分かかります)")
    out_dir = audio_path.parent / "separated"
    
    command = [
        "demucs",
        "-n", "htdemucs",
        "--two-stems", "vocals",
        "-o", str(out_dir),
        str(audio_path)
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        vocal_path = out_dir / "htdemucs" / audio_path.stem / "vocals.wav"
        if vocal_path.exists():
            print(f"[{audio_path.name}] 音源分離完了！ボーカルトラックを使用します。")
            return vocal_path
    except subprocess.CalledProcessError as e:
        print(f"[警告] Demucsの実行に失敗しました。元の音声を使用します。")
        print(f"==== Demucs エラー詳細 ====\n{e.stderr}\n=============================")
    except Exception as e:
        print(f"[警告] Demucs起動の予期せぬエラー: {e}")
        
    return audio_path

def postprocess_srt(srt_path: Path):
    """
    [プレースホルダー] 字幕の後処理
    """
    pass

# ==========================================
# メイン処理
# ==========================================
def setup_dirs():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def extract_audio_hq(video_path: Path, temp_audio_path: Path):
    """
    動画からFFmpegを用いて音声を【高品質 44.1kHz ステレオ】で抽出。
    """
    print(f"[{video_path.name}] 動画から音声を抽出中 (高品質: 44.1kHz ステレオ)...")
    command = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ac", "2", "-ar", "44100", str(temp_audio_path)
    ]
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def split_by_silence(segments, threshold=SILENCE_THRESHOLD):
    """
    ワード間の無音時間がthreshold秒以上の場合、セグメントを分割します。
    これにより「セリフ単位」で字幕が分かれるようになります。
    """
    new_segments = []
    
    for seg in segments:
        words = seg.get("words", [])
        speaker = seg.get("speaker", "")
        
        if not words:
            new_segments.append(seg)
            continue
        
        # ワードをグループに分割（無音閾値で区切る）
        current_group = [words[0]]
        groups = []
        
        for i in range(1, len(words)):
            prev_end = words[i - 1].get("end", 0)
            curr_start = words[i].get("start", 0)
            
            # 前のワードの終了と次のワードの開始の間に閾値以上の間がある
            if curr_start - prev_end >= threshold:
                groups.append(current_group)
                current_group = [words[i]]
            else:
                current_group.append(words[i])
        
        groups.append(current_group)
        
        # 各グループを新しいセグメントとして作成
        for group in groups:
            valid_words = [w for w in group if "start" in w and "end" in w]
            if not valid_words:
                continue
            
            text = "".join(w.get("word", "") for w in group).strip()
            if not text:
                continue
            
            new_seg = {
                "start": valid_words[0]["start"],
                "end": valid_words[-1]["end"],
                "text": text,
                "speaker": speaker,
                "words": group,
            }
            new_segments.append(new_seg)
    
    return new_segments


def assign_speakers_per_segment(segments):
    """
    各セグメントに対して、そのセグメント内のワードで最も多く出現する
    話者ラベルを「セグメント全体の話者」として割り当てます。
    ワード単位での分割は行わない（日本語の単語分割が荒いため）。
    """
    for seg in segments:
        words = seg.get("words", [])
        if not words:
            continue
        
        # ワードごとの話者をカウント
        speaker_counts = {}
        for w in words:
            sp = w.get("speaker", "")
            if sp:
                duration = w.get("end", 0) - w.get("start", 0)
                speaker_counts[sp] = speaker_counts.get(sp, 0) + max(duration, 0.01)
        
        if speaker_counts:
            seg["speaker"] = max(speaker_counts.items(), key=lambda x: x[1])[0]
    
    return segments


def merge_tiny_segments(segments, min_length=MIN_TEXT_LENGTH):
    """
    極小セグメント（1-2文字のゴミ）を前のセグメントに吸収します。
    """
    if not segments:
        return segments
    
    merged = [segments[0]]
    
    for seg in segments[1:]:
        text = seg.get("text", "").strip()
        
        # 極小セグメントは前のセグメントに結合
        if len(text) <= min_length and merged:
            prev = merged[-1]
            prev["text"] = prev["text"] + text
            prev["end"] = seg.get("end", prev["end"])
            # ワードも結合
            prev_words = prev.get("words", [])
            prev_words.extend(seg.get("words", []))
            prev["words"] = prev_words
        else:
            merged.append(seg)
    
    return merged


def format_srt(segments, output_path: Path):
    """
    セグメントリストからSRT形式のファイルを生成します。
    """
    MAX_LINE_WIDTH = 35
    
    def format_timestamp(seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds - int(seconds)) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    def wrap_text(text, width):
        if len(text) <= width:
            return text
        mid = len(text) // 2
        best_break = mid
        for i in range(max(0, mid - 10), min(len(text), mid + 10)):
            if text[i] in "。、？！?!,. ":
                best_break = i + 1
                break
        line1 = text[:best_break].rstrip()
        line2 = text[best_break:].lstrip()
        return f"{line1}\n{line2}"
    
    srt_entries = []
    counter = 1
    
    for seg in segments:
        start = seg.get("start")
        end = seg.get("end")
        text = seg.get("text", "").strip()
        
        if not text or start is None or end is None:
            continue
        
        speaker = seg.get("speaker", "")
        if speaker:
            display_text = f"[{speaker}] {text}"
        else:
            display_text = text
        
        formatted_text = wrap_text(display_text, MAX_LINE_WIDTH)
        
        srt_entries.append(
            f"{counter}\n"
            f"{format_timestamp(start)} --> {format_timestamp(end)}\n"
            f"{formatted_text}\n"
        )
        counter += 1
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_entries) + "\n")


def process_video_whisper(video_path: Path, vocal_audio: Path, original_audio: Path, asr_model, device: str):
    print(f"==================================================")
    print(f"[{video_path.name}] WhisperX 処理開始")
    print(f"==================================================")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_srt_path = Path(OUTPUT_DIR) / f"{video_path.stem}_{timestamp}.srt"
    
    try:
        # 4. WhisperX パイプライン（Demucs済みのボーカル音声を使用）
        print(f"[{video_path.name}] 音声ファイルをロード中...")
        audio = whisperx.load_audio(str(vocal_audio))
        
        print(f"[{video_path.name}] 文字起こし (ASR & VAD) 実行中...")
        result = asr_model.transcribe(audio, batch_size=4, language="ja")
        
        print(f"[{video_path.name}] Forced Alignment (完了時刻補正) 実行中...")
        model_a, metadata = whisperx.load_align_model(language_code="ja", device=device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
        
        result["language"] = "ja"
        
        # 4.5 話者分離 (Diarization) ※原音を使って精度を上げる
        hf_token = os.environ.get("HF_TOKEN")
        use_diarization = False
        if hf_token and hf_token.strip() != "YOUR_TOKEN_HERE":
            print(f"[{video_path.name}] 話者分離 (Diarization) 実行中... ※原音で解析")
            try:
                # 原音（BGM付き・ステレオ）を使って話者を識別する
                original_audio_data = whisperx.load_audio(str(original_audio))
                diarize_model = DiarizationPipeline(token=hf_token, device=device)
                diarize_segments = diarize_model(original_audio_data, min_speakers=1, max_speakers=6)
                result = whisperx.assign_word_speakers(diarize_segments, result)
                use_diarization = True
                print(f"[{video_path.name}] 話者分離完了！")
            except Exception as e:
                print(f"[警告] 話者分離に失敗しました。スキップします。({e})")
        else:
            print(f"[{video_path.name}] HF_TOKEN未設定のため話者分離をスキップします。")
        
        # 5. セリフ単位に分割（0.5秒以上の無音で区切り）
        print(f"[{video_path.name}] セリフ単位に分割中 (無音閾値: {SILENCE_THRESHOLD}秒)...")
        segments = result.get("segments", [])
        segments = split_by_silence(segments, SILENCE_THRESHOLD)
        
        # 6. 話者ラベルをセグメント単位で再割当（途中で切らない）
        if use_diarization:
            segments = assign_speakers_per_segment(segments)
        
        # 7. 極小セグメント（ゴミ）を吸収
        segments = merge_tiny_segments(segments)
        
        # 8. SRT出力
        print(f"[{video_path.name}] SRTファイル出力中...")
        format_srt(segments, output_srt_path)
        
        # 9. 後処理 (Placeholder)
        postprocess_srt(output_srt_path)
        
        print(f"[{video_path.name}] 完了！ -> {output_srt_path}")
        
    except Exception as e:
        print(f"[エラー] {video_path.name} の処理中にエラーが発生しました:\n{e}")

def main():
    setup_dirs()
    
    input_files = [p for p in Path(INPUT_DIR).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    
    if not input_files:
        print(f"[{INPUT_DIR}] フォルダ内に対象の動画ファイルが見つかりません。")
        print(f"対応拡張子: {', '.join(SUPPORTED_EXTENSIONS)}")
        return
        
    print(f"検出された動画ファイル数: {len(input_files)}")
    
    print("\n--- 【ステップ1】全動画の前処理（音源分離） ---")
    processed_videos = []
    for video_path in input_files:
        temp_hq_wav = video_path.with_suffix('.hq.wav')
        extract_audio_hq(video_path, temp_hq_wav)
        processed_audio = preprocess_audio(temp_hq_wav)
        vocal_audio = separate_bgm(processed_audio)
        # 原音（temp_hq_wav）も話者分離用に保存
        processed_videos.append((video_path, vocal_audio, temp_hq_wav))
    
    print("\n--- 【ステップ2】WhisperX 文字起こし ---")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    print(f"\nWhisperXモデル(large-v3, {compute_type}) をロードしています... (数分かかる場合があります)")
    print(f"利用デバイス: {device.upper()}")
    asr_model = whisperx.load_model("large-v3", device, compute_type=compute_type)
    
    for video_path, vocal_audio, temp_hq_wav in processed_videos:
        process_video_whisper(video_path, vocal_audio, temp_hq_wav, asr_model, device)
        # クリーンアップ
        if temp_hq_wav.exists():
            temp_hq_wav.unlink()
        sep_dir = video_path.parent / "separated"
        if sep_dir.exists():
            shutil.rmtree(sep_dir, ignore_errors=True)
        
    print("\n全ての処理が完了しました。")

if __name__ == "__main__":
    main()
