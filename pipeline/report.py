"""PDF rapor (ReportLab). Türkçe karakterler için DejaVu Sans gömülür."""
import io
import os
from datetime import datetime

import cv2
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from .config import FDI_ORDER, FONTS_DIR, LESION_NAMES_TR
from .viz import render_overlay

_FONTS_OK = False


def _fonts():
    global _FONTS_OK
    if not _FONTS_OK:
        pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(FONTS_DIR, "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(FONTS_DIR, "DejaVuSans-Bold.ttf")))
        _FONTS_OK = True


STAGE_HEX = {0: "#22C55E", 1: "#FACC15", 2: "#F97316", 3: "#EF4444"}
INK = colors.HexColor("#1F2937")


def _tint(hexcol, a):
    """Rengi beyazla karıştırır (a = rengin oranı)."""
    c = colors.HexColor(hexcol)
    return colors.Color(c.red * a + (1 - a), c.green * a + (1 - a), c.blue * a + (1 - a))


MUTED = colors.HexColor("#6B7280")
LINE = colors.HexColor("#E5E7EB")


def _styles():
    base = dict(fontName="DejaVu", textColor=INK, alignment=TA_LEFT)
    return dict(
        h1=ParagraphStyle("h1", fontSize=17, leading=21, **{**base, "fontName": "DejaVu-Bold"}),
        h2=ParagraphStyle("h2", fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4, **{**base, "fontName": "DejaVu-Bold"}),
        body=ParagraphStyle("body", fontSize=9.5, leading=13.5, **base),
        small=ParagraphStyle("small", fontSize=8, leading=11, **{**base, "textColor": MUTED}),
        cell=ParagraphStyle("cell", fontSize=8, leading=10.5, **base),
        cellb=ParagraphStyle("cellb", fontSize=8, leading=10.5, **{**base, "fontName": "DejaVu-Bold"}),
    )


def _odontogram(result, st):
    by = {t["fdi"]: t for t in result["teeth"]}
    rows = [[18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28],
            [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]]
    data, style = [], [("GRID", (0, 0), (-1, -1), 0.5, colors.white),
                       ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    abbr = {"caries": "Ç", "filling": "D", "root_canal": "K", "crown": "Kr"}
    for r, row in enumerate(rows):
        line = []
        for c, fdi in enumerate(row):
            t = by.get(fdi)
            if t is None:
                line.append(Paragraph(f"<font color='#9CA3AF'>{fdi}<br/>–</font>", st["cell"]))
                style.append(("BACKGROUND", (c, r), (c, r), colors.HexColor("#F3F4F6")))
                continue
            marks = " ".join(abbr[k] for k in t["findings"])
            line.append(Paragraph(f"<b>{fdi}</b><br/>{marks or '&nbsp;'}", st["cell"]))
            stg = t["bone"]["stage"] if t["bone"] else None
            bg = STAGE_HEX.get(stg, "#E5E7EB")
            style.append(("BACKGROUND", (c, r), (c, r), _tint(bg, 0.35)))
        data.append(line)
    tbl = Table(data, colWidths=[11 * mm] * 16, rowHeights=[11 * mm] * 2)
    tbl.setStyle(TableStyle(style))
    return tbl


def build_pdf(img, result, case_id, review=None):
    _fonts()
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"Pano-KDS rapor {case_id}", author="Pano-KDS")
    story = []
    story.append(Paragraph("Panoramik Röntgen Analiz Raporu", st["h1"]))
    story.append(Paragraph(
        f"Vaka: {case_id} &nbsp;·&nbsp; Tarih: {datetime.now().strftime('%d.%m.%Y %H:%M')} &nbsp;·&nbsp; "
        f"Diş modeli: {result['models']['teeth']['method']} &nbsp;·&nbsp; Lezyon modeli: "
        f"{(result['models']['lesions'] or {}).get('method', '–')}", st["small"]))
    if result.get("source", {}).get("synthetic"):
        story.append(Paragraph("<b>Not:</b> Bu görüntü sentetik bir demo vakasıdır (gerçek hasta değildir).", st["small"]))
    story.append(Spacer(1, 4 * mm))

    vis = render_overlay(img, result)
    ok, png = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    h, w = img.shape
    iw = doc.width
    story.append(Image(io.BytesIO(png.tobytes()), width=iw, height=iw * h / w))
    story.append(Paragraph("Kontur rengi kemik kaybı evresini gösterir: yeşil sağlıklı, sarı Evre I, turuncu Evre II, "
                           "kırmızı Evre III/IV. Kırmızı çizgiler CEJ–kret mesafesidir. Dolgu camgöbeği, kanal dolgusu "
                           "mavi, kron mor, çürük kırmızı dolguyla gösterilir.", st["small"]))

    s = result["summary"]
    story.append(Paragraph("Özet", st["h2"]))
    story.append(Paragraph(s["text"], st["body"]))
    kv = [["Tespit edilen diş", str(s["n_teeth"])],
          ["Eksik görünen dişler", ", ".join(map(str, s["missing"])) or "–"],
          ["Çürük şüphesi (diş)", str(s["lesion_tooth_counts"].get("caries", 0))],
          ["Dolgu / kanal / kron (diş)", f"{s['lesion_tooth_counts'].get('filling', 0)} / "
                                         f"{s['lesion_tooth_counts'].get('root_canal', 0)} / {s['lesion_tooth_counts'].get('crown', 0)}"],
          ["En ileri kemik kaybı evresi", s["max_stage_name"] or "–"],
          ["Ortalama kemik kaybı", f"%{s['mean_bone_loss']}" if s["mean_bone_loss"] is not None else "–"],
          ["Ölçek (px/mm)", f"{s['px_per_mm']} ({s['scale_source']})" if s["px_per_mm"] else "–"]]
    t = Table([[Paragraph(a, st["cellb"]), Paragraph(b, st["cell"])] for a, b in kv], colWidths=[60 * mm, doc.width - 60 * mm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)
    story.append(Paragraph("Odontogram", st["h2"]))
    story.append(_odontogram(result, st))
    story.append(Paragraph("Ç: çürük, D: dolgu, K: kanal dolgusu, Kr: kron, –: eksik diş. Hücre rengi kemik kaybı evresidir.",
                           st["small"]))

    story.append(PageBreak())
    story.append(Paragraph("Diş bazında bulgular", st["h2"]))
    head = ["FDI", "Diş", "Bulgular", "Kemik kaybı M / D (%)", "Evre", "Güven"]
    rows = [[Paragraph(h, st["cellb"]) for h in head]]
    style = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    by = {t["fdi"]: t for t in result["teeth"]}
    for fdi in FDI_ORDER:
        tt = by.get(fdi)
        if tt is None:
            continue
        b = tt["bone"]
        rows.append([Paragraph(f"<b>{fdi}</b>", st["cell"]),
                     Paragraph(tt["name"].split("–", 1)[-1].strip(), st["cell"]),
                     Paragraph(", ".join(LESION_NAMES_TR[k] for k in tt["findings"]) or "–", st["cell"]),
                     Paragraph(f"{b['mesial']} / {b['distal']}" if b else "ölçülemedi", st["cell"]),
                     Paragraph(b["stage_name"] if b else "–", st["cell"]),
                     Paragraph(f"{tt['confidence']:.2f}", st["cell"])])
        if b:
            style.append(("BACKGROUND", (4, len(rows) - 1), (4, len(rows) - 1), _tint(STAGE_HEX[b["stage"]], 0.3)))
    tbl = Table(rows, colWidths=[12 * mm, 46 * mm, 40 * mm, 34 * mm, 24 * mm, 16 * mm], repeatRows=1)
    tbl.setStyle(TableStyle(style))
    story.append(tbl)

    story.append(Spacer(1, 5 * mm))
    rv = []
    rv.append(Paragraph("Hekim değerlendirmesi", st["h2"]))
    if review and (review.get("note") or review.get("reviewer")):
        rv.append(Paragraph(f"<b>{review.get('reviewer') or 'İsimsiz'}</b> · {review.get('decision_tr', '')} · "
                            f"{review.get('updated_at', '')}", st["body"]))
        rv.append(Paragraph((review.get("note") or "").replace("\n", "<br/>"), st["body"]))
    else:
        rv.append(Paragraph("Henüz bir hekim değerlendirmesi eklenmedi.", st["small"]))
    story.append(KeepTogether(rv))
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph(
        "<b>Önemli:</b> " + result["disclaimer"] + " Kemik kaybı yüzdesi = (CEJ–kret − 2 mm) / (CEJ–apeks − 2 mm); "
        "evreleme 2017 AAP/EFP radyografik kemik kaybı aralıklarına göredir (%15 altı Evre I, %15–33 Evre II, "
        "%33 üstü Evre III/IV).", st["small"]))

    def _footer(canvas, d):
        canvas.saveState()
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(16 * mm, 8 * mm, "Pano-KDS · araştırma prototipi · tanı amaçlı değildir")
        canvas.drawRightString(A4[0] - 16 * mm, 8 * mm, f"Sayfa {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
