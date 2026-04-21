import os
import re
import sys
import subprocess
import imageio_ffmpeg

def get_video_dimensions(video_path: str, ffmpeg_exe: str) -> tuple:
    """ffmpegのstderr出力から動画の解像度を取得する。取得失敗時は(1920, 1080)を返す。"""
    result = subprocess.run(
        [ffmpeg_exe, "-i", video_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE
    )
    stderr = result.stderr.decode("utf-8", errors="replace")
    m = re.search(r"(\d{2,5})x(\d{2,5})", stderr)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 1920, 1080

def generate_ass_file(script_data: list, output_ass_path: str, width: int = 1920, height: int = 1080):
    """
    抽出された台本データを元にASS形式の字幕ファイルを生成する。
    """
    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Yu Gothic UI,60,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    
    def format_time(seconds: float) -> str:
        """秒数を H:MM:SS.cs 形式の文字列に変換する（ミリ秒精度から四捨五入）"""
        # ミリ秒精度の値からセンチ秒へ正確に丸める
        total_cs = round(seconds * 100)
        h = total_cs // 360000
        total_cs %= 360000
        m = total_cs // 6000
        total_cs %= 6000
        s = total_cs // 100
        cs = total_cs % 100
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    # セリフを追加
    events = []
    for item in script_data:
        start_time = format_time(item["start"])
        end_time = format_time(item["end"])
        spk_name = item.get("speaker_name", item.get("speaker", "UNKNOWN"))
        text = item["text"]
        
        # 話者名とテキストを組み合わせて表示
        # {\b1} は太字タグ
        display_text = f"{{\\b1}}{spk_name}{{\\b0}}\\N{text}"
        events.append(f"Dialogue: 0,{start_time},{end_time},Default,,0,0,0,,{display_text}")

    with open(output_ass_path, "w", encoding="utf-8") as f:
        f.write(ass_header)
        f.write("\n".join(events))
        f.write("\n")

def process_video_with_subs_and_timer(input_video_path: str, script_data: list, output_video_path: str, keep_audio: bool = False):
    """
    元動画にASS字幕とタイマーを焼き付けて出力する。
    keep_audio=True の場合は元音声を残す（テスト用）。
    """
    ass_path = "temp_subtitles.ass"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    width, height = get_video_dimensions(input_video_path, ffmpeg_exe)
    generate_ass_file(script_data, ass_path, width, height)

    # Windowsパス対応: ffmpegのsubtitlesフィルタではパスのエスケープ処理が必要な場合がある
    # 簡単な方法はカレントディレクトリの同層にある相対パスを使うこと
    ass_path_esc = ass_path.replace("\\", "/")

    # vf : timer描画 と ASS字幕描画
    vf_filter = f"drawtext=text='%{{pts\\:hms}}':x=30:y=30:fontsize=60:fontcolor=white:box=1:boxcolor=black@0.5,subtitles={ass_path_esc}"

    command = [
        ffmpeg_exe,
        "-y",
        "-i", input_video_path,
    ]
    if not keep_audio:
        command.append("-an")
    command += [
        "-vf", vf_filter,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        output_video_path
    ]
    
    try:
        result = subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        # FFmpegのエラーメッセージをログに表示
        if e.stderr:
            print(f"[FFmpeg ERROR] {e.stderr.decode('utf-8', errors='replace')}", file=sys.stderr)
            sys.stderr.flush()
        raise
    finally:
        if os.path.exists(ass_path):
            os.remove(ass_path)
            
    return output_video_path
