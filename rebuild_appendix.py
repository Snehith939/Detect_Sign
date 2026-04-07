"""
Regenerate the Appendix (pages 27-31, i.e. PDF indexes 36-40) as proper
Table + Paragraph format in exactly 3 pages, then splice them back into
doc_new.pdf replacing the original 5 appendix pages.
"""

import fitz                          # PyMuPDF
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import io

# ─────────────────────────────────────────────
# Build the 3-page appendix PDF in memory
# ─────────────────────────────────────────────
buf = io.BytesIO()

PAGE_W, PAGE_H = A4          # 595.27 x 841.89 pts
MARGIN_L = 2.5 * cm
MARGIN_R = 2.0 * cm
MARGIN_T = 2.2 * cm
MARGIN_B = 2.2 * cm

doc = SimpleDocTemplate(
    buf,
    pagesize=A4,
    leftMargin=MARGIN_L,
    rightMargin=MARGIN_R,
    topMargin=MARGIN_T,
    bottomMargin=MARGIN_B,
)

styles = getSampleStyleSheet()
W = PAGE_W - MARGIN_L - MARGIN_R   # usable width ≈ 440 pts

# ── Custom styles ──────────────────────────────────────────────────────────
H1 = ParagraphStyle(
    "AppendixH1",
    parent=styles["Heading1"],
    fontSize=16, leading=20, spaceAfter=4,
    textColor=colors.HexColor("#1a1a2e"),
    fontName="Helvetica-Bold",
    alignment=TA_CENTER,
)
H2 = ParagraphStyle(
    "AppendixH2",
    parent=styles["Heading2"],
    fontSize=11, leading=14, spaceBefore=10, spaceAfter=3,
    textColor=colors.HexColor("#16213e"),
    fontName="Helvetica-Bold",
)
BODY = ParagraphStyle(
    "AppendixBody",
    parent=styles["Normal"],
    fontSize=9.5, leading=13, spaceAfter=5,
    alignment=TA_JUSTIFY,
    fontName="Helvetica",
)
CODE = ParagraphStyle(
    "Code",
    parent=styles["Normal"],
    fontSize=8.5, leading=12,
    fontName="Courier",
    backColor=colors.HexColor("#f4f4f4"),
    leftIndent=8, rightIndent=8,
    spaceBefore=2, spaceAfter=2,
)
NOTE = ParagraphStyle(
    "Note",
    parent=styles["Normal"],
    fontSize=8.5, leading=11,
    fontName="Helvetica-Oblique",
    textColor=colors.HexColor("#555555"),
    leftIndent=10,
    spaceAfter=4,
)

# ── Table helper ────────────────────────────────────────────────────────────
def make_table(headers, rows, col_widths=None):
    HEADER_BG = colors.HexColor("#16213e")
    ALT_ROW    = colors.HexColor("#eef2ff")
    BORDER     = colors.HexColor("#8d99ae")

    cell_style = ParagraphStyle(
        "TC", fontSize=8.5, leading=11,
        fontName="Helvetica", alignment=TA_LEFT
    )
    hdr_style = ParagraphStyle(
        "TH", fontSize=8.5, leading=11,
        fontName="Helvetica-Bold",
        textColor=colors.white, alignment=TA_LEFT
    )

    data = [[Paragraph(h, hdr_style) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(c), cell_style) for c in row])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    row_backgrounds = [('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, ALT_ROW])]
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), HEADER_BG),
        ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
        ('GRID',       (0,0), (-1,-1), 0.4, BORDER),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING',   (0,0), (-1,-1), 6),
        ('RIGHTPADDING',  (0,0), (-1,-1), 6),
        ('VALIGN',        (0,0), (-1,-1), 'TOP'),
        *row_backgrounds,
    ]))
    return tbl


# ═══════════════════════════════════════════════════════════════════════════
# CONTENT
# ═══════════════════════════════════════════════════════════════════════════
story = []

# ── PAGE 1 ──────────────────────────────────────────────────────────────────
story.append(Paragraph("APPENDIX", H1))
story.append(HRFlowable(width="100%", thickness=1.5,
                         color=colors.HexColor("#16213e"), spaceAfter=8))

# A — Software & Hardware Requirements
story.append(Paragraph("Appendix A — Software &amp; Hardware Requirements", H2))
story.append(Paragraph(
    "The project was developed and tested on Windows 10/11 using Python 3.10 as the "
    "primary runtime. The deep learning framework is TensorFlow 2.13.1, which provides "
    "the Bidirectional LSTM implementation and training infrastructure. Real-time hand "
    "and pose landmark extraction relies on MediaPipe 0.10.x (Holistic pipeline), "
    "while OpenCV 4.x handles webcam input, frame processing, and result visualization. "
    "Numerical operations and array management are handled by NumPy 1.24.3. "
    "scikit-learn is used for train-test splitting and class balancing. Pandas supports "
    "CSV-based metadata filtering for the ASL Citizen dataset, and yt-dlp downloads "
    "selected WLASL videos. A minimum of 8 GB RAM and an Intel Core i5 / Ryzen 5 "
    "processor are recommended. The webcam must support at least 720p resolution.",
    BODY
))

hw_headers = ["Component", "Specification"]
hw_rows = [
    ["Operating System",         "Windows 10 / 11"],
    ["Programming Language",     "Python 3.10.x"],
    ["Deep Learning Framework",  "TensorFlow 2.13.1"],
    ["Landmark Detection",       "MediaPipe 0.10.x (Holistic)"],
    ["Computer Vision",          "OpenCV 4.x"],
    ["Numerical Computing",      "NumPy 1.24.3"],
    ["ML Utilities",             "scikit-learn (latest)"],
    ["Webcam",                   "Minimum 720p resolution"],
    ["RAM",                      "Minimum 8 GB"],
    ["Processor",                "Intel Core i5 / Ryzen 5 or higher"],
]
story.append(KeepTogether([
    make_table(hw_headers, hw_rows, col_widths=[W*0.45, W*0.55]),
    Spacer(1, 4),
]))

story.append(Spacer(1, 6))
story.append(Paragraph("<b>Python Libraries (requirements.txt):</b>", BODY))
story.append(Paragraph(
    "tensorflow &nbsp;&nbsp; mediapipe &nbsp;&nbsp; opencv-python &nbsp;&nbsp; numpy "
    "&nbsp;&nbsp; matplotlib &nbsp;&nbsp; scikit-learn &nbsp;&nbsp; pandas &nbsp;&nbsp; yt-dlp",
    CODE
))

story.append(Spacer(1, 10))

# B — Dataset & Feature Description
story.append(Paragraph("Appendix B — Dataset &amp; Feature Description", H2))
story.append(Paragraph(
    "The dataset consists of five ASL sign classes: <i>chair</i>, <i>father</i>, "
    "<i>hello</i>, <i>mother</i>, and <i>sit</i>. Each sign is stored as a sequence "
    "of 30 frames. For every frame, Google MediaPipe Holistic extracts pose and hand "
    "landmarks. Face mesh landmarks (1,404 features) were intentionally excluded "
    "because they add noise without improving sign discrimination. The resulting "
    "input tensor fed to the model has the shape <b>(batch, 30, 258)</b>.",
    BODY
))

feat_headers = ["Body Part", "Landmarks", "Features per Frame"]
feat_rows = [
    ["Pose",                "33",  "132  (x, y, z, visibility)"],
    ["Left Hand",           "21",  "63   (x, y, z)"],
    ["Right Hand",          "21",  "63   (x, y, z)"],
    ["Total (used)",        "75",  "258 features / frame"],
]
story.append(make_table(feat_headers, feat_rows, col_widths=[W*0.30, W*0.22, W*0.48]))

# ── PAGE 2 ──────────────────────────────────────────────────────────────────
# C — Model Architecture
story.append(Spacer(1, 10))
story.append(Paragraph("Appendix C — Model Architecture", H2))
story.append(Paragraph(
    "A Bidirectional LSTM network was selected to capture temporal gesture patterns "
    "in both forward and reverse directions. Batch normalisation layers stabilise "
    "training after each recurrent layer, and dropout layers mitigate overfitting. "
    "Two dense layers with L2 regularisation further compress the representation "
    "before the final softmax output layer that produces probability scores across "
    "the five sign classes.",
    BODY
))

arch_headers = ["Layer", "Units / Shape", "Details"]
arch_rows = [
    ["Input",                  "(30 × 258)",        "Landmark sequence per sign"],
    ["Bidirectional LSTM 1",   "128 units",         "BatchNorm → Dropout (0.4)"],
    ["Bidirectional LSTM 2",   "64 units",          "BatchNorm → Dropout (0.4)"],
    ["Dense 1",                "64 (ReLU)",         "L2 = 0.001, BatchNorm → Dropout (0.4)"],
    ["Dense 2",                "32 (ReLU)",         "L2 = 0.001, Dropout (0.3)"],
    ["Output",                 "5 (Softmax)",       "Probability over 5 sign classes"],
]
story.append(make_table(arch_headers, arch_rows,
                         col_widths=[W*0.28, W*0.22, W*0.50]))

story.append(Spacer(1, 8))
story.append(Paragraph("<b>Training Parameters:</b>", BODY))

train_headers = ["Parameter", "Value"]
train_rows = [
    ["Optimizer",            "Adam  (lr = 0.001)"],
    ["Loss Function",        "Categorical Cross-Entropy"],
    ["Batch Size",           "16"],
    ["Max Epochs",           "500  (Early Stopping: patience = 50)"],
    ["LR Scheduler",         "ReduceLROnPlateau  (factor = 0.5, patience = 20)"],
    ["Data Augmentation",    "Noise, Scale, Mirror, Temporal Jitter, Speed, Combined"],
    ["Augmentation Target",  "250 samples per class  (training set only)"],
]
story.append(make_table(train_headers, train_rows, col_widths=[W*0.38, W*0.62]))

# ── PAGE 3 ──────────────────────────────────────────────────────────────────
story.append(Spacer(1, 10))

# D — Evaluation Results
story.append(Paragraph("Appendix D — Model Evaluation Results", H2))
story.append(Paragraph(
    "The trained model was evaluated on a held-out test set of <b>750 samples</b> "
    "(150 per class), achieving an overall test accuracy of <b>99.2%</b>. "
    "The only misclassifications occurred in the <i>hello</i> class: 4 samples were "
    "predicted as <i>mother</i> and 2 as <i>chair</i>, attributable to similar "
    "hand-near-face motion patterns shared by these signs.",
    BODY
))

eval_headers = ["Sign Class", "Precision", "Recall", "F1-Score"]
eval_rows = [
    ["chair",      "0.987",  "1.000",  "0.993"],
    ["father",     "1.000",  "1.000",  "1.000"],
    ["hello",      "1.000",  "0.960",  "0.980"],
    ["mother",     "0.974",  "1.000",  "0.987"],
    ["sit",        "1.000",  "1.000",  "1.000"],
    ["Macro Avg",  "0.992",  "0.992",  "0.992"],
]
story.append(make_table(eval_headers, eval_rows,
                         col_widths=[W*0.28, W*0.24, W*0.24, W*0.24]))

story.append(Spacer(1, 8))

# E — How to Run the Project
story.append(Paragraph("Appendix E — How to Run the Project", H2))
story.append(Paragraph(
    "The project is fully script-based and can be executed from the command line. "
    "After installing all required dependencies via <i>pip</i>, the user may optionally "
    "collect custom training data using the webcam, retrain the model, and finally launch "
    "the real-time sign detection interface. The trained model and labelled class data are "
    "already included in the repository, so steps 2 and 3 are optional.",
    BODY
))

run_headers = ["Step", "Command", "Description"]
run_rows = [
    ["1", "pip install -r requirements.txt",          "Install all Python dependencies"],
    ["2", "py -3.10 collect_data.py",                 "Collect webcam sign sequences (optional)"],
    ["3", "py -3.10 train_lstm.py",                   "Train the LSTM model (optional)"],
    ["4", "py -3.10 predict_realtime.py",             "Launch real-time sign detection"],
]
story.append(make_table(run_headers, run_rows,
                         col_widths=[W*0.06, W*0.44, W*0.50]))

story.append(Spacer(1, 6))
story.append(Paragraph(
    "<b>Notes:</b> Press <b>q</b> in the webcam window to quit. "
    "The system recognises: <i>chair · father · hello · mother · sit</i>. "
    "Confidence threshold: <b>0.65</b> &nbsp;|&nbsp; Frame smoothing: <b>EMA (α = 0.25)</b>.",
    NOTE
))

story.append(Spacer(1, 12))
story.append(HRFlowable(width="100%", thickness=0.8,
                         color=colors.HexColor("#8d99ae"), spaceAfter=4))
story.append(Paragraph("<i>End of Appendix</i>", NOTE))

# ── Build PDF ────────────────────────────────────────────────────────────────
doc.build(story)
new_pages_pdf = buf.getvalue()

# ─────────────────────────────────────────────────────────────────────────────
# Splice into original doc_new.pdf
# Old appendix = pages 37-41 (0-indexed 36-40), i.e. 5 pages
# We will replace them with the 3 new pages
# ─────────────────────────────────────────────────────────────────────────────
original = fitz.open(r"E:\Detect_Sign\doc_new.pdf")
new_app  = fitz.open("pdf", new_pages_pdf)   # open from bytes

# Check how many pages the new appendix has
print(f"Original doc pages: {len(original)}")
print(f"New appendix pages: {len(new_app)}")

# Also check sizes
for i in range(len(new_app)):
    pg = new_app[i]
    print(f"  New page {i+1}: {pg.rect}")

# Build output document
out = fitz.open()

# Part 1: pages 1-36 (0-indexed 0-35)
out.insert_pdf(original, from_page=0, to_page=35)

# Part 2: new 3 appendix pages
out.insert_pdf(new_app, from_page=0, to_page=len(new_app)-1)

# Part 3: any pages after old appendix (i.e. after page index 40)
if len(original) > 41:
    out.insert_pdf(original, from_page=41, to_page=len(original)-1)

out.save(r"E:\Detect_Sign\doc_new.pdf", garbage=4, deflate=True)
out.close()
original.close()
new_app.close()

final_path = r"E:\Detect_Sign\doc_new.pdf"
print(f"Done! New doc_new.pdf has {fitz.open(final_path).page_count} pages.")
