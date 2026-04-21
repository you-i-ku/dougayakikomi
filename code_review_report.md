# 全体コードレビュー報告

## ファイル構成

| ファイル | 役割 | 状態 |
|---|---|---|
| [app.py](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/app.py) (211行) | Streamlit UI・全体フロー制御 | ✅ 良好 |
| [audio_pipeline.py](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/audio_pipeline.py) (226行) | 音声抽出・文字起こし・話者分離 | ⚠️ 注意点あり |
| [pdf_pipeline.py](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/pdf_pipeline.py) (84行) | 縦書きPDF生成 | ⚠️ 軽微な問題あり |
| [video_pipeline.py](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/video_pipeline.py) (91行) | 字幕＆タイマー付き動画生成 | ⚠️ 軽微な問題あり |
| [run.bat](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/run.bat) (75行) | 起動スクリプト | ✅ 良好 |
| [install.bat](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/install.bat) (48行) | 環境セットアップ | ✅ 良好 |

---

## [app.py](file:///c:/Users/you/Desktop/株式会社Voice Total Promotion様向け/case002-convert-script-tool/app.py) — ✅ 良好

### 良い点
- 3段階のステージ遷移（upload → edit_script → generate_output）が明快
- `st.progress()` + `st.status()` による進捗UI
- エラー時に `traceback.format_exc()` を `st.code()` で表示
- `st.session_state` の適切な使用

### 潜在的な問題

#### 1. ステージ3 の再実行問題 (L160-209)
```
ステージ3に入るたびに PDF生成と動画生成が再実行される
```
- ブラウザをリロードしたり、ダウンロードボタンを押すたびに [generate_pdf()](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/pdf_pipeline.py#61-84) と [process_video_with_subs_and_timer()](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/video_pipeline.py#54-91) が再度実行される
- **対策案**: 生成済みかどうかを `st.session_state` でフラグ管理する

#### 2. `temp_video_path` がハードコード (L58)
- `"temp_input_video.mp4"` 固定。複数ユーザーが同時に使うと上書きされる
- ローカル利用なので実害は小さいが、`tempfile.mktemp()` を使うのがベター

---

## [audio_pipeline.py](file:///c:/Users/you/Desktop/株式会社Voice Total Promotion様向け/case002-convert-script-tool/audio_pipeline.py) — ⚠️ 注意点あり

### 良い点
- NumPy 2.0互換パッチ (L28-29) が適切
- Windows CUDA DLLパッチ (L33-39) が適切
- 詳細なログ出力 + `sys.stdout.flush()` でクラッシュ前にログが見える
- `_kept_model_ref` によるctranslate2 segfault回避

### 潜在的な問題

#### 1. 🔴 [diarize_audio](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/audio_pipeline.py#113-148) で `del pipeline` + `gc.collect()` がまだ残っている (L142-143)
```python
del pipeline     # ← pyannote のモデルで同じ segfault が起きる可能性あり
gc.collect()     # ← デストラクタ強制呼び出し
```
- pyannote の Pipeline はPyTorch ベースなので ctranslate2 ほど危険ではないが、念のため `_kept_model_ref` と同じ方式にするのが安全

#### 2. 🟡 `finally` ブロックで [.wav](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/temp_input_video.mp4.wav) 削除 (L223-225)
- 処理が成功した場合のみ削除で十分
- エラー時にも消されるとデバッグ用に [.wav](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/temp_input_video.mp4.wav) を確認できない

#### 3. 🟡 未使用の import (L3-4)
- `gc` と [time](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/video_pipeline.py#24-35) — [transcribe_audio](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/audio_pipeline.py#70-112) からは使わなくなった。[diarize_audio](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/audio_pipeline.py#113-148) の `gc.collect()` でのみ使用

---

## [pdf_pipeline.py](file:///c:/Users/you/Desktop/株式会社Voice Total Promotion様向け/case002-convert-script-tool/pdf_pipeline.py) — ⚠️ 軽微

### 潜在的な問題

#### 1. 🟡 フォント `Noto Serif JP` がローカルに無い場合 (L17)
- `font-family: "Noto Serif JP", serif;` — このフォントがPCにインストールされていないと、ブラウザデフォルトの serif フォントにフォールバックする
- **対策案**: Google Fonts CDN を `<head>` 内でインポートする、または `"Yu Mincho"` 等のWindows標準フォントを追加

#### 2. 🟡 `file:///` パスに日本語が含まれる場合 (L76)
- `page.goto(f"file:///{os.path.abspath(html_path)}")` — CWDに日本語が含まれるとURLエンコードの問題が起きうる
- 現在は `temp_script.html` なので相対パス自体に日本語は入らないが、CWDが日本語パス（株式会社Voice...）なので注意

---

## [video_pipeline.py](file:///c:/Users/you/Desktop/株式会社Voice Total Promotion様向け/case002-convert-script-tool/video_pipeline.py) — ⚠️ 軽微

### 潜在的な問題

#### 1. 🟡 ASS字幕のフォント (L18)
- `Arial` フォント指定。日本語表示に問題が出る可能性あり
- **対策案**: `"Yu Gothic"` や `"Meiryo"` 等の日本語フォントを指定

#### 2. 🟡 [video_pipeline.py](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/video_pipeline.py) L41 で `item["speaker"]` にフォールバック
```python
spk_name = item.get("speaker_name", item["speaker"])
```
- ステージ3から呼ばれる時は `final_data` に `speaker_name` が含まれるので問題なし
- ただし `speaker` キーが存在しない場合に `KeyError` になる

#### 3. 🟢 `subprocess.DEVNULL` でFFmpegエラーが見えない (L85)
- 動画エンコードが失敗しても `check=True` で例外は出るが、FFmpegのエラーメッセージが見えない
- デバッグ時に不便

---

## 総合評価

### ✅ 要件との適合
|  要件 | 状態 |
|---|---|
| 動画アップロード | ✅ 実装済み (2GBまで対応) |
| 文字起こし (Whisper) | ✅ 実装済み (small, CUDA/CPU自動切替) |
| 話者分離 (pyannote) | ✅ 実装済み (HFトークン認証) |
| セリフ編集UI | ✅ 実装済み (DataFrame editor) |
| 話者名マッピング | ✅ 実装済み |
| 縦書きPDF出力 | ✅ 実装済み (Playwright) |
| 字幕付き動画出力 | ✅ 実装済み (ASS + FFmpeg) |
| タイマー表示 | ✅ 実装済み (drawtext) |
| 音声削除 | ✅ 実装済み (-an) |
| 進捗表示 | ✅ 実装済み (プログレスバー + ステータス) |
| ローカル完結 | ✅ Whisperモデルは初回DL後ローカル |

### 🔴 今すぐ対応すべき問題
1. [diarize_audio](file:///c:/Users/you/Desktop/%E6%A0%AA%E5%BC%8F%E4%BC%9A%E7%A4%BEVoice%20Total%20Promotion%E6%A7%98%E5%90%91%E3%81%91/case002-convert-script-tool/audio_pipeline.py#113-148) の `del pipeline` + `gc.collect()` → Whisperと同じsegfaultの可能性

### 🟡 改善推奨
1. ステージ3の再生成防止(session_stateフラグ)
2. ASS字幕フォントを日本語対応に
3. PDF生成のフォントフォールバック改善
