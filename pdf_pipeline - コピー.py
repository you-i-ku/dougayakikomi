import os
from pathlib import Path
from jinja2 import Template
from playwright.sync_api import sync_playwright

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="UTF-8">
    <title>台本</title>
    <link href="https://fonts.googleapis.com/css2?family=Noto+Serif+JP:wght@400;700&display=swap" rel="stylesheet">
    <style>
        @page {
            size: A4 portrait;
            margin: 20mm;
        }
        body {
            font-family: "Noto Serif JP", "Yu Mincho", "MS Mincho", serif;
            writing-mode: vertical-rl; /* 縦書き設定 */
            margin: 0;
            padding: 0;
            font-size: 14pt;
            line-height: 2.0;
            height: 100vh; /* 縦型ページ全体を使うため */
        }
        .line {
            display: flex;
            flex-direction: row; /* 縦書き時の横並びはブロック単位 */
            margin-bottom: 20px;
            page-break-inside: avoid;
        }
        .speaker {
            font-weight: bold;
            margin-bottom: 10px;
            border-left: 1px solid #000;
            padding-left: 5px;
        }
        .text {
            margin-top: 5px;
        }
        .timestamp {
            font-size: 9pt;
            color: #666;
            margin-top: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        {% for item in script_data %}
        <div class="line">
            <div class="speaker">{{ item.speaker_name }}</div>
            <div class="text">{{ item.text }}</div>
            <!-- <div class="timestamp">[{{ item.start }}]</div> -->
        </div>
        {% endfor %}
    </div>
</body>
</html>
"""

def generate_pdf(script_data: list, output_pdf_path: str):
    """
    Jinja2でHTMLを生成し、Playwrightを使って縦書きPDFとして保存する。
    script_data format: [{"start": 1.5, "end": 3.0, "speaker_name": "太郎", "text": "こんにちは"}]
    """
    template = Template(HTML_TEMPLATE)
    html_content = template.render(script_data=script_data)
    
    html_path = "temp_script.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        # 日本語パス対応: Path.as_uri()でfile:// URLを正しく生成
        file_url = Path(html_path).resolve().as_uri()
        page.goto(file_url)
        page.pdf(path=output_pdf_path, format="A4")
        browser.close()
        
    if os.path.exists(html_path):
        os.remove(html_path)
        
    return output_pdf_path
