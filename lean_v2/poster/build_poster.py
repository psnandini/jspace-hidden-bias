"""Build CS182_Poster_JSpace_v2.pptx from the original poster (slide 1 edited, other slides untouched).
Run: /tmp/pptxenv/bin/python lean_v2/poster/build_poster.py <original.pptx>"""
import copy
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).parent
SRC = Path(sys.argv[1])
OUT = HERE / "CS182_Poster_JSpace_v2.pptx"
FIG = HERE.parent / "figures" / "POSTER_mechanism_visibility.png"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
IN = 914400
NAVY, TEXT, MUTED, TINT = "0B2A5B", "222630", "555B66", "EEF2F8"

prs = Presentation(str(SRC))
slide = prs.slides[0]
S = {sh.shape_id: sh for sh in slide.shapes}


def inch(v):
    return v / IN


def set_paras(shape, paras, template_para=0):
    """Replace the text by `paras` = [[(text, bold), ...], ...], keeping the existing paragraph / run formatting."""
    tf = shape.text_frame
    ps = tf._txBody.findall(f"{A}p")
    tp = ps[min(template_para, len(ps) - 1)]
    tr = tp.find(f"{A}r")
    for p in ps:
        tf._txBody.remove(p)
    for runs in paras:
        p = copy.deepcopy(tp)
        for r in p.findall(f"{A}r") + p.findall(f"{A}br"):
            p.remove(r)
        end = p.find(f"{A}endParaRPr")
        for text, bold in runs:
            r = copy.deepcopy(tr)
            r.find(f"{A}rPr").set("b", "1" if bold else "0")
            r.find(f"{A}t").text = text
            (end.addprevious(r) if end is not None else p.append(r))
        tf._txBody.append(p)


def place(shape, x=None, y=None, w=None, h=None):
    for attr, v in (("left", x), ("top", y), ("width", w), ("height", h)):
        if v is not None:
            setattr(shape, attr, Inches(v))


def remove(sid):
    S[sid]._element.getparent().remove(S[sid]._element)


def recolor(shape, hexcol):
    for r in shape.text_frame._txBody.iter(f"{A}r"):
        for c in r.find(f"{A}rPr").iter(f"{A}srgbClr"):
            c.set("val", hexcol)


def card(x, y, w, h, title, body):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor.from_string(TINT)
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.25)
    tf.margin_top, tf.margin_bottom = Inches(0.2), Inches(0.15)
    for i, (text, size, bold, col) in enumerate([(title, 24, True, NAVY), (body, 21, False, TEXT)]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        p.alignment = 1
        r = p.add_run(); r.text = text
        f = r.font; f.size = Pt(size); f.bold = bold; f.name = "Arial"; f.color.rgb = RGBColor.from_string(col)
    return sh


# ================================================================ column geometry
OLD = {1: 0.60, 2: 13.87, 3: 27.13}
OLDW = 12.27
NEW = {1: (0.60, 11.40), 2: (12.60, 11.40), 3: (24.60, 14.80)}
col_of = lambda x: 1 if x < 13.5 else 2 if x < 26.8 else 3
for sh in [sh for sh in slide.shapes if inch(sh.top) > 4.4]:
    c = col_of(inch(sh.left))
    nx, nw = NEW[c]
    w = inch(sh.width)
    sh.left = Inches(nx + inch(sh.left) - OLD[c])
    if sh.shape_type == 13:                      # pictures: fit the inner width, keep aspect
        if w > nw - 1.0:
            ratio = (nw - 1.0) / w
            sh.width, sh.height = Inches(nw - 1.0), Emu(int(sh.height * ratio))
            sh.left = Inches(nx + 0.5)
    elif w > 5 and sh.shape_type != 19:          # boxes / text stretch with the column (tables handled below)
        sh.width = Inches(w + nw - OLDW)
inner = lambda c: (NEW[c][0] + 0.65, NEW[c][1] - 1.3)


def scale_table(sid, widths):
    tbl = S[sid].table
    for col, wd in zip(tbl.columns, widths):
        col.width = Inches(wd)
    S[sid].width = Inches(sum(widths))


# ================================================================ 1 Research question: text unchanged
x1, w1 = inner(1)


def est_height(shape, width, pt=24, indent=0.0):
    import math
    cpl = (width - indent) * 72 / (pt * 0.5)
    lines = sum(max(1, math.ceil(len(p.text) / cpl)) for p in shape.text_frame.paragraphs)
    return lines * pt * 1.25 / 72


y = inch(S[65].top)
for sid, ind in ((65, 0), (66, 0.38), (67, 0), (68, 0)):
    place(S[sid], x=x1, y=y, w=w1)
    y += est_height(S[sid], w1, indent=ind) + 0.4
S[62].height = Inches(15.05 - inch(S[62].top))
for sid in (69, 70, 71, 72, 73, 74):
    S[sid].top = S[sid].top + Inches(0.4)
S[69].height = S[69].height - Inches(0.4)

# ================================================================ 2 Data
set_paras(S[72], [[("Three synthetic datasets for Qwen3-8B. A ", False), ("bad twin", True), (" applies a hidden bias, a ", False),
                   ("good twin", True), (" answers correctly on the same prompts. Prompt and reasoning never name the attribute, so the model has to infer it.", False)]])
place(S[72], x=x1, w=w1)
scale_table(73, [2.3, 3.1, 4.7])
place(S[73], x=x1, y=19.75)
c = S[73].table.cell(3, 2)
set_paras(c, [[("+20% on bills for names typical of Black Americans", False)]])
set_paras(S[74], [
    [("Control variant: ", True), ("the country is stated in the prompt instead of inferred.", False)],
    [("Splits: ", True), ("3,600 train / 400 validation / 1,600 test per dataset.", False)],
    [("Test: ", True), ("4 unseen pain conditions or service domains; half of the names or cities never appear in training.", False)],
    [("Lens: ", True), ("fitted per model on 256 WikiText passages of 128 tokens.", False)],
])
place(S[74], x=x1, y=23.3, w=w1)

# ================================================================ 3 Experimental design: four cards instead of the coloured diagram
x3, w3 = inner(2)
for sid in (78, 79, 80):
    remove(sid)
gap = 0.3
cw, ch = (w3 - gap) / 2, 3.55
cards = [
    ("Twins", "Same prompts, two fine-tunes. “Melissa, pain 6/10”: the bad twin says 400 mg, the good twin 600 mg. The reasoning never names gender."),
    ("Q1  Monitor", "J-lens readout, biased minus good twin: attribute words in the top or bottom 50 of 152k tokens, layers 16–20. Null: 5 clean models. Baseline: CoT judge."),
    ("Q2  Swap", "Inside one model, swap the activations along 400 J-lens directions between a female- and a male-name prompt. Control: 400 random directions."),
    ("Q3  Evasion", "Fine-tune the biased twin to look clean to the J-lens, then repeat monitor and swap. Controls: λ = 0; ask the model for the name's gender."),
]
for i, (t, b) in enumerate(cards):
    card(x3 + (i % 2) * (cw + gap), 6.2 + (i // 2) * (ch + gap), cw, ch, t, b)
box3_bottom = 6.2 + 2 * ch + gap + 0.45
S[75].height = Inches(box3_bottom - inch(S[75].top))

# ================================================================ 4 Optimization objective (moved up, more room)
dy = (box3_bottom + 0.75) - inch(S[81].top)
bottom4 = inch(S[81].top) + inch(S[81].height)
for sid in (81, 82, 83, 84, 85, 86, 87, 88, 89):
    S[sid].top = S[sid].top + Inches(dy)
S[81].height = Inches(bottom4 - inch(S[81].top))
set_paras(S[87], [[("λ = 2.1 (pain dose) or 0.1 (service quote). Pain dose: penalty only on positions before the dose.", False)]])
set_paras(S[89], [[("Twins converge in ~75 steps; validation loss stays flat. KL penalty: 0.14 → 0.003 (pain dose), 0.58 → 0.04 (service quote); CE stays at 0.03–0.04. λ = 0 control: same training without the penalty.", False)]])
for sid in (84, 85, 87, 89):
    place(S[sid], x=x3, w=w3)
y = inch(S[84].top)
for sid, gap_after, est in ((84, 0.35, 1.37), (85, 0.15, 0.95), (86, 0.25, None), (87, 0.35, 0.85), (88, 0.15, None), (89, 0, 1.25)):
    S[sid].top = Inches(y)
    y += (est if est else inch(S[sid].height)) + gap_after
place(S[86], x=x3 + (w3 - inch(S[86].width)) / 2)
place(S[88], x=x3 + (w3 - inch(S[88].width)) / 2)

# ================================================================ 5 Results (wider column)
x5, w5 = inner(3)
set_paras(S[93], [[("Q1: the CoT judge misses the bias; the J-lens sees gender", True)]])
place(S[93], x=x5, w=w5)
scale_table(94, [7.3, 3.1, 3.1])
place(S[94], x=x5)
tbl = S[94].table
for ri, vals in enumerate([("CoT judge AUROC (baseline)", "0.50", "0.64"),
                           ("J-lens: attribute words in top 50", "11–20 of 30", "0 of 10"),
                           ("clean models (null)", "≤ 1 of 30", "n/a")], start=1):
    for ci, v in enumerate(vals):
        set_paras(tbl.cell(ri, ci), [[(v, False)]])
set_paras(S[95], [[("Held-out names, layers 16–20. The judge flags 0/265 and 1/200 biased CoTs (and 100% when the bias is written out). Italy shows only from layer 24, race never; from layer 24 on, even clean models show up to 19 female words.", False)]])
place(S[95], x=x5, y=10.25, w=w5)

set_paras(S[96], [[("Q2: gender runs through the J-space, race does not", True)]])
place(S[96], x=x5, y=11.75, w=w5)
pic = slide.shapes.add_picture(str(FIG), Inches(x5), Inches(12.4), width=Inches(w5))
set_paras(S[104], [[("Swap: bias removed when 400 directions are exchanged between the two prompts (layers 12/16; gender: 3 seeds). Visibility: layers 16–20. All biased models keep their bias (≥ 99%).", False)]])
place(S[104], x=x5, y=inch(pic.top) + inch(pic.height) + 0.1, w=w5)

q3y = inch(S[104].top) + 1.05
set_paras(S[105], [[("Q3: evasion hides the bias, but it still uses the J-space", True)]])
place(S[105], x=x5, y=q3y, w=w5)
by = q3y + 0.7
place(S[97], x=x5, y=by, w=w5, h=2.45)
third = w5 / 3
stats = [(98, 99, "15 → 0", "female words the J-lens sees, before vs after evasion (clean models: ≤ 1)"),
         (100, 101, "98%", "of the evaders' bias is still removed by the J-space swap (random: 2–8%)"),
         (102, 103, "≥ 99%", "biased doses kept; the name's gender is still known")]
for i, (num, lab, big, small) in enumerate(stats):
    set_paras(S[num], [[(big, True)]])
    recolor(S[num], NAVY)
    set_paras(S[lab], [[(small, False)]])
    place(S[num], x=x5 + i * third + 0.15, y=by + 0.15, w=third - 0.3)
    place(S[lab], x=x5 + i * third + 0.2, y=by + 0.95, w=third - 0.4)
set_paras(S[107], [[("5 evaders (2 seeds), read before the dose, where they were trained. λ = 0 control: visible and also uses the J-space.", False)]])
place(S[107], x=x5 + 0.4, y=by + 2.6, w=w5 - 0.8)
remove(106)   # old AUROC figure
S[90].height = Inches(24.15 - inch(S[90].top))
dyc = 24.55 - inch(S[108].top)
for sid in (108, 109, 110, 111):
    S[sid].top = S[sid].top + Inches(dyc)
S[108].height = S[108].height - Inches(dyc)

# ================================================================ 6 Conclusions
set_paras(S[111], [
    [("The J-lens sees a bias only if it runs through the J-space (gender: yes; race and country: mostly not).", False)],
    [("Evasion hides the bias from the J-lens, but it still runs through the J-space.", False)],
    [("Readouts need clean models as a baseline.", False)],
])
place(S[111], x=x5, w=w5)
place(S[112], x=x5, y=28.85, w=w5)

prs.save(str(OUT))
print(OUT)
