"""Compile report/report.md and embedded PNG figures into report/report.pdf via ReportLab."""

from __future__ import annotations

import hashlib
import io
import re
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _format_inline(text: str) -> str:
    """Convert basic Markdown inline formatting (**bold**, *italic*, `code`, $math$) to ReportLab XML."""
    escaped = escape(text)
    escaped = re.sub(r"\$([^$]+)\$", r"<i>\1</i>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<font name='Courier' size='8.5'>\1</font>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", escaped)
    return escaped


def _render_equation_image(eq_latex: str, cache_dir: Path) -> Image:
    """Render a LaTeX display equation to a crisp PNG via Matplotlib mathtext."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(eq_latex.encode("utf-8")).hexdigest()[:12]
    out_png = cache_dir / f"eq_{digest}.png"

    # Replace \text{...} with \mathrm{...} for Matplotlib mathtext compatibility.
    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\\mathrm{\1}", eq_latex.strip())
    fig = plt.figure(figsize=(6.2, 0.72), dpi=220)
    fig.patch.set_facecolor("#f7fafc")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.text(0.5, 0.5, f"${cleaned}$", ha="center", va="center", fontsize=12, color="#1a365d")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", pad_inches=0.08, facecolor="#f7fafc")
    plt.close(fig)
    out_png.write_bytes(buf.getvalue())

    with PILImage.open(out_png) as im:
        pw, ph = im.size
    disp_h = min(1.35 * cm, (ph / 220.0) * 2.54 * cm)
    disp_w = disp_h * (pw / ph)
    img = Image(str(out_png), width=disp_w, height=disp_h)
    img.hAlign = "CENTER"
    return img


def _add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#4a5568"))
    if doc.page > 1:
        canvas.drawString(2.0 * cm, 1.2 * cm, "CO401 Artificial Intelligence | Tezpur University")
        canvas.drawRightString(A4[0] - 2.0 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(md_path: Path, pdf_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=25,
        alignment=1,
        textColor=colors.HexColor("#1a202c"),
        spaceAfter=14,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11.5,
        leading=16,
        alignment=1,
        textColor=colors.HexColor("#2d3748"),
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1a365d"),
        spaceBefore=14,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#2b6cb0"),
        spaceBefore=10,
        spaceAfter=4,
    )
    h3_style = ParagraphStyle(
        "H3",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#2d3748"),
        spaceBefore=8,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.4,
        leading=13.2,
        textColor=colors.HexColor("#1a202c"),
        spaceAfter=4,
        alignment=4,  # justify
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=16,
        firstLineIndent=-10,
        spaceAfter=3,
        alignment=0,
    )
    code_style = ParagraphStyle(
        "CodeBlock",
        fontName="Courier",
        fontSize=8.2,
        leading=10.5,
        textColor=colors.HexColor("#1a202c"),
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.8,
        leading=12,
        alignment=1,
        textColor=colors.HexColor("#4a5568"),
        spaceAfter=10,
    )
    eq_style = ParagraphStyle(
        "Equation",
        parent=styles["Normal"],
        fontName="Courier-Bold",
        fontSize=9.3,
        leading=13,
        alignment=1,
        textColor=colors.HexColor("#1a365d"),
        backColor=colors.HexColor("#edf2f7"),
        borderPadding=6,
        spaceBefore=4,
        spaceAfter=6,
    )

    story: list = []

    # Dedicated Title Page parsed up to first '---' separator.
    story.append(Spacer(1, 2.2 * cm))
    story.append(Paragraph("TEZPUR UNIVERSITY", subtitle_style))
    story.append(Paragraph("Department of Computer Science and Engineering", subtitle_style))
    story.append(Paragraph("Course: CO401 Artificial Intelligence (Mini-Project Report)", subtitle_style))
    story.append(Spacer(1, 1.0 * cm))
    story.append(
        Paragraph(
            "Interactive 9x9 Go Opponent and Practice Tutor using UCT-based Monte Carlo Tree Search with RAVE",
            title_style,
        )
    )
    story.append(Spacer(1, 0.8 * cm))

    members_data = [
        ["Sl. No.", "Student Name", "Roll Number", "Role / Contribution"],
        ["1", "Deepak", "CSB23069", "Rules Engine, MCTS+RAVE, Experiments & Report"],
        ["2", "[Name]", "[Roll No.]", "[Contribution]"],
        ["3", "[Name]", "[Roll No.]", "[Contribution]"],
    ]
    members_table = Table(members_data, colWidths=[1.5 * cm, 3.8 * cm, 3.2 * cm, 7.5 * cm])
    members_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a365d")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (2, 0), (2, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(members_table)
    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph("Date: November 27, 2026", subtitle_style))
    story.append(PageBreak())

    # Skip cover block in report.md up to the first '---' line.
    start_idx = 0
    for idx, ln in enumerate(lines):
        if ln.strip() == "---":
            start_idx = idx + 1
            break

    i = start_idx
    n = len(lines)
    max_img_width = A4[0] - 4.0 * cm

    eq_tmp_ctx = tempfile.TemporaryDirectory()
    eq_cache = Path(eq_tmp_ctx.name)
    try:
        while i < n:
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            if stripped == "---":
                story.append(Spacer(1, 6))
                i += 1
                continue

            # Fenced code block
            if stripped.startswith("```"):
                code_lines: list[str] = []
                i += 1
                while i < n and not lines[i].strip().startswith("```"):
                    code_lines.append(lines[i])
                    i += 1
                i += 1
                block = Preformatted("\n".join(code_lines), code_style)
                t = Table([[block]], colWidths=[max_img_width])
                t.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f7fafc")),
                            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e0")),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                            ("TOPPADDING", (0, 0), (-1, -1), 6),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ]
                    )
                )
                story.append(KeepTogether([t, Spacer(1, 6)]))
                continue

            # Display equation block $$...$$
            if stripped.startswith("$$"):
                eq_lines = [stripped.strip("$").strip()]
                if not (stripped.endswith("$$") and len(stripped) > 4):
                    i += 1
                    while i < n and not lines[i].strip().endswith("$$"):
                        eq_lines.append(lines[i].strip())
                        i += 1
                    if i < n:
                        eq_lines.append(lines[i].strip().rstrip("$").strip())
                i += 1
                eq_txt = " ".join(part for part in eq_lines if part)
                eq_img = _render_equation_image(eq_txt, eq_cache)
                story.append(KeepTogether([Spacer(1, 2), eq_img, Spacer(1, 4)]))
                continue

            # Image: ![caption](relpath)
            img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
            if img_match:
                cap, rel = img_match.groups()
                img_file = (md_path.parent / rel).resolve()
                if img_file.exists():
                    with PILImage.open(img_file) as pil_im:
                        pw, ph = pil_im.size
                    disp_w = min(max_img_width, 14.5 * cm)
                    disp_h = disp_w * (ph / pw)
                    if disp_h > 8.2 * cm:
                        disp_h = 8.2 * cm
                        disp_w = disp_h * (pw / ph)
                    rl_img = Image(str(img_file), width=disp_w, height=disp_h)
                    rl_img.hAlign = "CENTER"
                    story.append(
                        KeepTogether([Spacer(1, 4), rl_img, Spacer(1, 3), Paragraph(escape(cap), caption_style)])
                    )
                i += 1
                continue

            # Markdown table
            if stripped.startswith("|") and i + 1 < n and set(lines[i + 1].strip().replace("|", "").replace("-", "").replace(":", "").strip()) == set():
                table_rows: list[list[Paragraph]] = []
                header_cells = [c.strip() for c in stripped.strip("|").split("|")]
                num_cols = len(header_cells)
                tbl_hdr_style = ParagraphStyle(
                    "TblHdr", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.3, leading=10.5, textColor=colors.white
                )
                tbl_cell_style = ParagraphStyle(
                    "TblCell", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, leading=10.5, textColor=colors.HexColor("#1a202c")
                )
                table_rows.append([Paragraph(_format_inline(c), tbl_hdr_style) for c in header_cells])
                i += 2
                while i < n and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    while len(cells) < num_cols:
                        cells.append("")
                    table_rows.append([Paragraph(_format_inline(c), tbl_cell_style) for c in cells[:num_cols]])
                    i += 1

                col_w = max_img_width / num_cols
                tbl = Table(table_rows, colWidths=[col_w] * num_cols, repeatRows=1)
                tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(KeepTogether([Spacer(1, 4), tbl, Spacer(1, 8)]))
                continue

            # Headings
            if stripped.startswith("### "):
                story.append(Paragraph(_format_inline(stripped[4:]), h3_style))
                i += 1
                continue
            if stripped.startswith("## "):
                story.append(Paragraph(_format_inline(stripped[3:]), h1_style))
                i += 1
                continue
            if stripped.startswith("# "):
                story.append(Paragraph(_format_inline(stripped[2:]), h1_style))
                i += 1
                continue

            # Bullet or numbered list
            if stripped.startswith("- ") or stripped.startswith("* "):
                story.append(Paragraph("• " + _format_inline(stripped[2:]), bullet_style))
                i += 1
                continue
            num_match = re.match(r"^(\d+\.)\s+(.*)$", stripped)
            if num_match:
                prefix, rest = num_match.groups()
                story.append(Paragraph(f"<b>{prefix}</b> " + _format_inline(rest), bullet_style))
                i += 1
                continue

            # Paragraph (join consecutive non-blank plain lines)
            para_lines = [stripped]
            i += 1
            while i < n:
                nxt = lines[i].strip()
                if (
                    not nxt
                    or nxt.startswith("#")
                    or nxt.startswith("- ")
                    or nxt.startswith("* ")
                    or nxt.startswith("```")
                    or nxt.startswith("$$")
                    or nxt.startswith("|")
                    or nxt.startswith("![")
                    or nxt == "---"
                    or re.match(r"^\d+\.\s+", nxt)
                ):
                    break
                para_lines.append(nxt)
                i += 1
            story.append(Paragraph(_format_inline(" ".join(para_lines)), body_style))

        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=A4,
            leftMargin=2.0 * cm,
            rightMargin=2.0 * cm,
            topMargin=2.0 * cm,
            bottomMargin=1.9 * cm,
            title="Interactive 9x9 Go Opponent and Practice Tutor using UCT-based MCTS with RAVE",
            author="Deepak (CSB23069), Tezpur University",
        )
        doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    finally:
        eq_tmp_ctx.cleanup()


if __name__ == "__main__":
    build_pdf(Path("report/report.md"), Path("report/report.pdf"))
    print("Built report/report.pdf")
