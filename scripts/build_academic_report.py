"""Build the academic PDF from editable prose and existing experiment figures only."""
from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report/academic_report_source.json"
OUT = ROOT / "output/pdf/action_chunking_report.pdf"
FIGURES = ROOT / "artifacts/final_evaluation/figures"


def main():
    font_dir = Path('/usr/share/fonts/truetype/dejavu')
    for name, file in [('Text', 'DejaVuSerif.ttf'), ('TextBold', 'DejaVuSerif-Bold.ttf'),
                       ('Sans', 'DejaVuSans.ttf'), ('SansBold', 'DejaVuSans-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
    body = ParagraphStyle('Body', fontName='Text', fontSize=10, leading=13.1, spaceAfter=7)
    heading = ParagraphStyle('Heading', fontName='SansBold', fontSize=13, leading=17,
                             spaceBefore=5, spaceAfter=9, keepWithNext=True)
    styles = {
        'paragraph': body,
        'heading': heading,
        'title': ParagraphStyle('Title', fontName='SansBold', fontSize=19, leading=24,
                                spaceAfter=9),
        'subtitle': ParagraphStyle('Subtitle', fontName='Sans', fontSize=9, leading=12,
                                   spaceAfter=13, textColor=colors.HexColor('#444444')),
        'equation': ParagraphStyle('Equation', parent=body, fontSize=10.2, leading=20,
                                   alignment=TA_CENTER, spaceBefore=3, spaceAfter=7),
        'reference': ParagraphStyle('Reference', parent=body, fontSize=8.5, leading=11,
                                    spaceAfter=5, splitLongWords=True),
        'caption': ParagraphStyle('Caption', fontName='Sans', fontSize=8.4, leading=11,
                                  spaceBefore=5, spaceAfter=10),
        'cell': ParagraphStyle('Cell', fontName='Sans', fontSize=8.6, leading=11.5),
    }
    source = json.loads(SOURCE.read_text())
    story, markdown = [], ['# ' + source['title'], '']
    for page_index, page in enumerate(source['pages']):
        if page_index:
            story.append(PageBreak())
        for block in page:
            kind = block['type']
            if kind == 'figure':
                path = FIGURES / block['file']
                from PIL import Image as PILImage
                with PILImage.open(path) as im:
                    width, height = im.size
                image = Image(str(path), width=block['width'],
                              height=block['width'] * height / width)
                caption = Paragraph(escape(block['caption']), styles['caption'])
                story.append(KeepTogether([image, caption]))
                markdown += [f"![{block['caption']}](../artifacts/final_evaluation/figures/{block['file']})", '']
            elif kind == 'table':
                data = [[Paragraph(escape(str(value)), styles['cell']) for value in row]
                        for row in [block['headers'], *block['rows']]]
                table = Table(data, colWidths=block['widths'], repeatRows=1)
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eeeeee')),
                    ('LINEBELOW', (0, 0), (-1, 0), 0.7, colors.black),
                    ('LINEBELOW', (0, -1), (-1, -1), 0.4, colors.HexColor('#aaaaaa')),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                    ('TOPPADDING', (0, 0), (-1, -1), 4),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                    ('LEFTPADDING', (0, 0), (-1, -1), 6),
                ]))
                story += [table, Spacer(1, 10)]
                markdown += ['| ' + ' | '.join(block['headers']) + ' |',
                             '| ' + ' | '.join('---' for _ in block['headers']) + ' |']
                markdown += ['| ' + ' | '.join(map(str, row)) + ' |' for row in block['rows']]
                markdown += ['']
            else:
                content = block['text'] if kind == 'equation' else escape(block['text'])
                if kind == 'subtitle':
                    content = content.replace('\n', '<br/>')
                story.append(Paragraph(content, styles[kind]))
                if kind != 'title':
                    prefix = '## ' if kind == 'heading' else ''
                    markdown += [prefix + block['text'], '']
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('Sans', 8)
        canvas.setFillColor(colors.HexColor('#555555'))
        canvas.drawString(54, 30, 'Project 3 | Action Chunking | Parts 1 and 2')
        canvas.drawRightString(558, 30, str(doc.page))
        canvas.restoreState()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=(612, 792), leftMargin=54, rightMargin=54,
                            topMargin=44, bottomMargin=48, title=source['title'],
                            author=source.get('identification', {}).get('student_name', 'Project 3'), subject='Imitation learning in PushT')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    (ROOT / 'report/academic_report.md').write_text('\n'.join(markdown))
    print(OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
