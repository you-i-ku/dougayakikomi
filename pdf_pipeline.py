import os
import asyncio
import sys
from pathlib import Path
from jinja2 import Template
from playwright.sync_api import sync_playwright

CUTS_PER_PAGE = 8  # 1ページあたりのカット数

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="UTF-8">
    <title>台本</title>
    <style>
        @page {
            size: A4 portrait;
            margin: 15mm;
        }
        body {
            font-family: "Noto Serif JP", "Yu Mincho", "MS Mincho", serif;
            margin: 0;
            padding: 0;
            font-size: 10pt;
        }
        .page {
            width: 100%;
        }
        .script-table {
            border-collapse: collapse;
            width: 100%;
            direction: rtl;
            table-layout: fixed;
        }
        .script-table th,
        .script-table td {
            border: 1px solid black;
            writing-mode: vertical-rl;
            text-orientation: upright;
            padding: 2mm;
            overflow: hidden;
            word-break: break-all;
        }
        .label-col {
            width: 8mm;
            text-align: center;
            font-size: 9pt;
            background-color: #f0f0f0;
        }
        .num-row th {
            height: 8mm;
            font-weight: bold;
            text-align: center;
            vertical-align: middle;
        }
        .scene-row td {
            height: 120mm;
            vertical-align: top;
        }
        .timestamp {
            font-size: 8pt;
            color: #666;
        }
        .divider-row td {
            height: 5mm;
            background-color: #e0e0e0;
            font-size: 8pt;
            text-align: center;
            vertical-align: middle;
        }
        .audio-row td {
            height: 80mm;
            vertical-align: top;
        }
        .speaker {
            font-weight: bold;
            display: block;
            margin-bottom: 2mm;
        }
        .page-num {
            text-align: center;
            margin-top: 3mm;
            font-size: 9pt;
            direction: ltr;
        }
    </style>
</head>
<body>
{% for page in pages %}
<div class="page"{% if not loop.last %} style="page-break-after: always"{% endif %}>
    <table class="script-table">
        <colgroup>
            <col style="width: 8mm">
            {% for cut in page.cuts %}<col>{% endfor %}
        </colgroup>
        <tr class="num-row">
            <th class="label-col">C</th>
            {% for cut in page.cuts %}<th>{{ cut.number }}</th>{% endfor %}
        </tr>
        <tr class="scene-row">
            <td class="label-col">画&#x000D;&#x000A;面</td>
            {% for cut in page.cuts %}<td><span class="timestamp">{{ cut.timestamp }}</span></td>{% endfor %}
        </tr>
        <tr class="divider-row">
            <td class="label-col">M</td>
            {% for cut in page.cuts %}<td></td>{% endfor %}
        </tr>
        <tr class="audio-row">
            <td class="label-col">音&#x000D;&#x000A;声</td>
            {% for cut in page.cuts %}
            <td><span class="speaker">{{ cut.speaker }}</span>「{{ cut.text }}」</td>
            {% endfor %}
        </tr>
    </table>
    <div class="page-num">1-{{ page.page_num }}</div>
</div>
{% endfor %}
</body>
</html>
"""


def _format_timestamp(seconds: float) -> str:
    """秒数を M:SS.mmm 形式にフォーマット（ミリ秒精度）"""
    m = int(seconds) // 60
    s = seconds - m * 60
    return f"{m}:{s:06.3f}"


def build_pages(script_data: list) -> list:
    """
    script_dataをページリストに変換。
    各ページは最大CUTS_PER_PAGE個のカットを持つ。
    """
    pages = []
    for i in range(0, len(script_data), CUTS_PER_PAGE):
        chunk = script_data[i:i + CUTS_PER_PAGE]
        cuts = []
        for j, item in enumerate(chunk):
            start = item.get("start", 0)
            end = item.get("end", 0)
            cuts.append({
                "number": i + j + 1,
                "speaker": item.get("speaker_name", ""),
                "text": item.get("text", ""),
                "timestamp": f"{_format_timestamp(start)}〜{_format_timestamp(end)}"
            })
        pages.append({"cuts": cuts, "page_num": len(pages) + 1})
    return pages


def generate_pdf(script_data: list, output_pdf_path: str):
    """
    Jinja2でHTMLを生成し、Playwrightを使って台本グリッド形式のPDFとして保存する。
    script_data format: [{"start": 1.5, "end": 3.0, "speaker_name": "太郎", "text": "こんにちは"}]
    """
    # Windowsでの NotImplementedError 対策
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    pages = build_pages(script_data)
    template = Template(HTML_TEMPLATE)
    html_content = template.render(pages=pages)

    html_path = "temp_script.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            file_url = Path(html_path).resolve().as_uri()
            page.goto(file_url)
            page.pdf(path=output_pdf_path, format="A4")
            browser.close()
    except Exception as e:
        print(f"Playwright Error: {e}")
        raise e
    finally:
        if os.path.exists(html_path):
            os.remove(html_path)

    return output_pdf_path
