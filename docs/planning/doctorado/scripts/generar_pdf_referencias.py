"""
Convierte docs/planning/doctorado/referencias.md a PDF para poder compartirlo/imprimirlo
fuera del repositorio. Markdown -> HTML (python-markdown, con tablas y anclas de
encabezado) -> PDF (Chromium headless via Playwright, "imprimir a PDF").

Requiere el navegador de Playwright instalado una vez:
    python -m playwright install chromium

Uso:
    python docs/planning/doctorado/scripts/generar_pdf_referencias.py
"""
import os

PROJECT_ROOT = "/lustre/home/mlozano/boneage-predictor"
DOC_DIR = os.path.join(PROJECT_ROOT, "docs/planning/doctorado")
MD_PATH = os.path.join(DOC_DIR, "referencias.md")
HTML_PATH = os.path.join(DOC_DIR, "scripts", "_referencias_tmp.html")
PDF_DIR = os.path.join(DOC_DIR, "pdfs")
PDF_PATH = os.path.join(PDF_DIR, "referencias.pdf")

import markdown
from playwright.sync_api import sync_playwright

CSS = """
@page { margin: 2cm 1.8cm; }
body {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 10.5pt;
    line-height: 1.45;
    color: #1a1a1a;
    max-width: 100%;
}
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 6px; }
h2 { font-size: 15pt; margin-top: 28px; border-bottom: 1px solid #ccc; padding-bottom: 4px; page-break-before: auto; }
h3 { font-size: 12pt; margin-top: 18px; color: #1a5276; }
h4 { font-size: 11pt; margin-top: 14px; color: #1a5276; }
blockquote {
    background: #f4f6f8; border-left: 4px solid #5b8ff9; margin: 0.8em 0;
    padding: 0.5em 1em; font-size: 9.5pt; color: #333;
}
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 0.8em 0; }
th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: left; vertical-align: top; }
th { background: #eef2f7; }
code { background: #eef2f7; padding: 1px 4px; border-radius: 3px; font-size: 9.5pt; }
a { color: #1a5276; text-decoration: none; }
hr { border: none; border-top: 1px solid #ccc; margin: 1.5em 0; }
p { margin: 0.5em 0; }
strong { color: #1a1a1a; }
"""


def main():
    md_text = open(MD_PATH, encoding="utf-8").read()
    body_html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
        extension_configs={"toc": {"anchorlink": False}},
    )
    full_html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Referencias</title>
<style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>"""

    os.makedirs(os.path.dirname(HTML_PATH), exist_ok=True)
    os.makedirs(PDF_DIR, exist_ok=True)
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(full_html)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(f"file://{HTML_PATH}")
        page.pdf(
            path=PDF_PATH,
            format="Letter",
            print_background=True,
            margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
        )
        browser.close()

    os.remove(HTML_PATH)
    print(f"PDF guardado en: {PDF_PATH}")


if __name__ == "__main__":
    main()
