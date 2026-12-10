"""Generate 100 cohesive, text-free visual cards (SVG + shared Pillow renderer) for EN->ES catalog."""
import html
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / 'data/v2/catalog_es_en_100.json'
VISUAL_DIR = ROOT / 'web/static/visual_es'
VISUAL_DIR.mkdir(parents=True, exist_ok=True)
EMOJI_FONT_PATH = Path(r'C:\Windows\Fonts\seguiemj.ttf')

TOPIC_STYLES = {
    'animals': {'bg': '#edf7f5', 'accent': '#cde9e3', 'ring': '#82c5b9', 'motif': 'horizon'},
    'food': {'bg': '#fff6eb', 'accent': '#fce5c5', 'ring': '#dfaa66', 'motif': 'plate'},
    'home': {'bg': '#eef4fb', 'accent': '#d5e4f5', 'ring': '#7da5d0', 'motif': 'frame'},
    'clothing': {'bg': '#f6effa', 'accent': '#e7d5f3', 'ring': '#ad85cb', 'motif': 'diamond'},
    'people': {'bg': '#fdf1f3', 'accent': '#f7d8de', 'ring': '#d48697', 'motif': 'halo'},
    'travel_objects': {'bg': '#eef8fc', 'accent': '#d1ecf7', 'ring': '#66add0', 'motif': 'orb'},
}

# Each word maps to ('emoji', primary_glyph) OR ('vector', vector_kind, primary_color, secondary_color)
# Strictly NO word text inside illustrations so visual recall never leaks answers.
VISUAL_SPECS = {
    # 1. Animals (18)
    'gato': ('emoji', '🐈'),
    'perro': ('emoji', '🐕'),
    'oso': ('emoji', '🐻'),
    'mono': ('emoji', '🐒'),
    'raton': ('emoji', '🐁'),
    'caballo': ('emoji', '🐎'),
    'pollo': ('emoji', '🐔'),
    'pescado': ('emoji', '🐟'),
    'pato': ('emoji', '🦆'),
    'toro': ('emoji', '🐂'),
    'leon': ('emoji', '🦁'),
    'pinguino': ('emoji', '🐧'),
    'tortuga': ('emoji', '🐢'),
    'cerdo': ('emoji', '🐖'),
    'conejo': ('emoji', '🐇'),
    'pajaro': ('emoji', '🐦'),
    'elefante': ('emoji', '🐘'),
    'arana': ('emoji', '🕷'),

    # 2. Food & Drinks (18)
    'agua': ('emoji', '💧'),
    'pan': ('emoji', '🍞'),
    'pasta': ('emoji', '🍝'),
    'leche': ('emoji', '🥛'),
    'queso': ('emoji', '🧀'),
    'manzana': ('emoji', '🍎'),
    'carne': ('emoji', '🥩'),
    'sopa': ('emoji', '🍲'),
    'arroz': ('emoji', '🍚'),
    'papa': ('emoji', '🥔'),
    'limon': ('emoji', '🍋'),
    'tomate': ('emoji', '🍅'),
    'huevo': ('emoji', '🥚'),
    'cebolla': ('emoji', '🧅'),
    'fresa': ('emoji', '🍓'),
    'jugo': ('emoji', '🧃'),
    'te': ('emoji', '🍵'),
    'cafe': ('emoji', '☕'),

    # 3. Home & Kitchen (16)
    'casa': ('emoji', '🏠'),
    'puerta': ('emoji', '🚪'),
    'ventana': ('emoji', '🪟'),
    'cama': ('emoji', '🛏'),
    'mesa': ('vector', 'table', '#9a5b32', '#c8834b'),
    'silla': ('emoji', '🪑'),
    'sofa': ('emoji', '🛋'),
    'lampara': ('vector', 'lamp', '#e29f2a', '#2b4d66'),
    'cocina': ('emoji', '🍳'),
    'bano': ('emoji', '🛁'),
    'horno': ('vector', 'oven', '#455a6e', '#d67845'),
    'escritorio': ('vector', 'desk', '#5d7388', '#225968'),
    'espejo': ('vector', 'mirror', '#7ec0d6', '#54738e'),
    'plato': ('emoji', '🍽'),
    'cuchara': ('emoji', '🥄'),
    'cuchillo': ('emoji', '🔪'),

    # 4. Clothing & Style (16)
    'camisa': ('emoji', '👕'),
    'zapato': ('emoji', '👞'),
    'abrigo': ('emoji', '🧥'),
    'sombrero': ('emoji', '👒'),
    'corbata': ('vector', 'tie', '#b93f4b', '#e5a349'),
    'traje': ('vector', 'suit', '#25394f', '#eef3f8'),
    'falda': ('vector', 'skirt', '#3a6fb0', '#244b7a'),
    'botas': ('emoji', '🥾'),
    'ropa': ('vector', 'clothes', '#1d8a8e', '#e2983d'),
    'vestido': ('emoji', '👗'),
    'pantalones': ('emoji', '👖'),
    'sueter': ('vector', 'sweater', '#c45b3e', '#f2cf8d'),
    'cinturon': ('vector', 'belt', '#6d442b', '#e3b349'),
    'cartera': ('vector', 'wallet', '#8d5331', '#cfa166'),
    'paraguas': ('emoji', '☂'),
    'reloj': ('emoji', '⌚'),

    # 5. People & Roles (16)
    'hombre': ('emoji', '👨'),
    'mujer': ('emoji', '👩'),
    'nino': ('emoji', '👦'),
    'nina': ('emoji', '👧'),
    'hermano': ('vector', 'sibling_m', '#267780', '#e6b17a'),
    'hermana': ('vector', 'sibling_f', '#894d8c', '#e6b17a'),
    'abuelo': ('emoji', '👴'),
    'abuela': ('emoji', '👵'),
    'tio': ('emoji', '🧔'),
    'tia': ('vector', 'aunt', '#c26b3f', '#f4d19b'),
    'doctor': ('vector', 'doctor', '#1d7d74', '#d84545'),
    'maestro': ('vector', 'teacher', '#2b678b', '#e0a943'),
    'policia': ('emoji', '👮'),
    'cocinero': ('vector', 'chef', '#ffffff', '#2e4a62'),
    'rey': ('emoji', '🤴'),
    'reina': ('emoji', '👸'),

    # 6. City, Travel & Objects (16)
    'libro': ('emoji', '📖'),
    'diario': ('emoji', '📰'),
    'carta': ('emoji', '✉'),
    'television': ('emoji', '📺'),
    'dinero': ('emoji', '💵'),
    'telefono': ('emoji', '📱'),
    'llaves': ('emoji', '🔑'),
    'botella': ('vector', 'bottle', '#2686a8', '#8cd3ea'),
    'vaso': ('vector', 'glass', '#469ac4', '#dff4fb'),
    'estacion': ('emoji', '🚉'),
    'piscina': ('emoji', '🏊'),
    'coche': ('emoji', '🚗'),
    'avion': ('emoji', '✈'),
    'hotel': ('emoji', '🏨'),
    'hospital': ('emoji', '🏥'),
    'museo': ('emoji', '🏛'),
}


def _vector_shapes_svg_and_pil(kind: str, c1: str, c2: str):
    """Return list of geometric shape dicts in canonical 400x280 coordinates."""
    if kind == 'table':
        return [
            ('rect', (95, 118, 305, 138, 6), c1, None),
            ('rect', (114, 138, 130, 224, 3), c2, None),
            ('rect', (270, 138, 286, 224, 3), c2, None),
            ('rect', (130, 146, 270, 156, 2), c2, None),
            ('rect', (175, 86, 212, 118, 5), '#498c94', None),
        ]
    if kind == 'lamp':
        return [
            ('polygon', [(160, 62), (240, 62), (262, 128), (138, 128)], c1, None),
            ('polygon', [(144, 128), (256, 128), (282, 206), (118, 206)], '#fae39c', None),
            ('rect', (194, 128, 206, 218, 3), c2, None),
            ('rect', (156, 214, 244, 228, 6), c2, None),
        ]
    if kind == 'oven':
        return [
            ('rect', (125, 58, 275, 222, 12), c1, '#243544'),
            ('rect', (145, 72, 255, 90, 4), '#7b92a6', None),
            ('circle', (162, 81, 5), c2, None),
            ('circle', (184, 81, 5), c2, None),
            ('circle', (216, 81, 5), c2, None),
            ('circle', (238, 81, 5), c2, None),
            ('rect', (145, 108, 255, 198, 8), '#263847', '#d8e3ec'),
            ('rect', (160, 140, 240, 174, 4), c2, None),
        ]
    if kind == 'desk':
        return [
            ('rect', (152, 62, 248, 120, 8), c2, None),
            ('rect', (162, 70, 238, 110, 4), '#a8dfeb', None),
            ('rect', (190, 120, 210, 134, 2), '#334e63', None),
            ('rect', (88, 134, 312, 152, 5), c1, None),
            ('rect', (104, 152, 162, 220, 4), '#3d566b', None),
            ('rect', (276, 152, 294, 220, 4), c1, None),
        ]
    if kind == 'mirror':
        return [
            ('rect', (142, 46, 258, 224, 58), c2, None),
            ('rect', (154, 58, 246, 212, 46), c1, None),
            ('polygon', [(172, 84), (195, 74), (180, 186), (162, 196)], '#d9f4fc', None),
        ]
    if kind == 'tie':
        return [
            ('polygon', [(178, 52), (222, 52), (212, 82), (188, 82)], c1, '#7c242e'),
            ('polygon', [(188, 82), (212, 82), (228, 196), (200, 234), (172, 196)], c1, '#7c242e'),
            ('polygon', [(183, 124), (218, 110), (221, 126), (181, 140)], c2, None),
            ('polygon', [(178, 164), (223, 150), (226, 166), (175, 180)], c2, None),
        ]
    if kind == 'suit':
        return [
            ('polygon', [(118, 72), (168, 56), (232, 56), (282, 72), (264, 222), (136, 222)], c1, None),
            ('polygon', [(168, 56), (232, 56), (200, 152)], c2, None),
            ('polygon', [(192, 68), (208, 68), (204, 140), (196, 140)], '#9b2d3b', None),
            ('rect', (148, 142, 182, 152, 3), c2, None),
        ]
    if kind == 'skirt':
        return [
            ('rect', (154, 64, 246, 86, 4), c2, None),
            ('polygon', [(154, 86), (246, 86), (286, 218), (114, 218)], c1, None),
            ('polygon', [(180, 86), (192, 86), (174, 218), (156, 218)], '#538bd0', None),
            ('polygon', [(208, 86), (220, 86), (244, 218), (226, 218)], '#538bd0', None),
        ]
    if kind == 'clothes':
        return [
            ('polygon', [(152, 92), (200, 62), (248, 92)], None, '#5e4378'),
            ('rect', (130, 96, 270, 150, 12), c1, None),
            ('rect', (130, 156, 270, 210, 12), c2, None),
            ('rect', (184, 96, 216, 110, 4), '#ffffff', None),
        ]
    if kind == 'sweater':
        return [
            ('polygon', [(144, 68), (256, 68), (296, 144), (270, 160), (246, 120), (246, 218), (154, 218), (154, 120), (130, 160), (104, 144)], c1, None),
            ('rect', (174, 62, 226, 80, 6), c2, None),
            ('polygon', [(154, 134), (200, 156), (246, 134), (246, 152), (200, 174), (154, 152)], c2, None),
        ]
    if kind == 'belt':
        return [
            ('circle', (200, 140, 74), None, c1),
            ('rect', (110, 122, 290, 158, 10), c1, None),
            ('rect', (176, 114, 226, 166, 8), c2, '#8b6320'),
            ('rect', (188, 126, 214, 154, 4), TOPIC_STYLES['clothing']['accent'], None),
        ]
    if kind == 'wallet':
        return [
            ('rect', (112, 82, 288, 202, 16), c1, None),
            ('rect', (126, 94, 274, 190, 10), c2, None),
            ('rect', (218, 124, 292, 162, 8), '#5f321b', None),
            ('circle', (238, 143, 7), '#f2c96c', None),
        ]
    if kind == 'bottle':
        return [
            ('rect', (182, 46, 218, 68, 4), '#174d66', None),
            ('polygon', [(184, 68), (216, 68), (232, 108), (232, 224), (168, 224), (168, 108)], c1, None),
            ('rect', (168, 132, 232, 178, 2), c2, None),
        ]
    if kind == 'glass':
        return [
            ('polygon', [(148, 68), (252, 68), (236, 222), (164, 222)], c2, c1),
            ('polygon', [(156, 118), (244, 118), (234, 214), (166, 214)], '#55b3dc', None),
            ('rect', (198, 44, 208, 162, 3), '#e27d46', None),
        ]
    if kind == 'sibling_m':
        return [
            ('circle', (164, 106, 32), c1, None),
            ('rect', (124, 146, 204, 220, 22), c1, None),
            ('circle', (236, 112, 30), c2, None),
            ('rect', (198, 150, 274, 220, 20), '#2d5c78', None),
        ]
    if kind == 'sibling_f':
        return [
            ('circle', (164, 106, 32), c1, None),
            ('polygon', [(128, 220), (144, 146), (184, 146), (200, 220)], c1, None),
            ('circle', (236, 112, 30), c2, None),
            ('polygon', [(200, 220), (216, 150), (256, 150), (272, 220)], '#b05677', None),
        ]
    if kind == 'aunt':
        return [
            ('circle', (200, 108, 42), c2, None),
            ('circle', (184, 108, 12), None, '#2e4a62'),
            ('circle', (216, 108, 12), None, '#2e4a62'),
            ('rect', (146, 158, 254, 224, 28), c1, None),
            ('circle', (200, 62, 18), '#7a4528', None),
        ]
    if kind == 'doctor':
        return [
            ('rect', (130, 134, 270, 226, 24), '#ffffff', '#b8cddb'),
            ('circle', (200, 92, 34), '#ecc098', None),
            ('rect', (193, 156, 207, 202, 2), c2, None),
            ('rect', (177, 172, 223, 186, 2), c2, None),
            ('circle', (200, 56, 12), c1, None),
        ]
    if kind == 'teacher':
        return [
            ('rect', (110, 58, 290, 174, 10), c1, '#a97744'),
            ('rect', (126, 76, 274, 156, 4), '#1f5370', None),
            ('rect', (144, 96, 204, 108, 3), c2, None),
            ('rect', (144, 118, 242, 128, 3), '#dfeef5', None),
            ('circle', (246, 198, 24), '#ecc098', None),
        ]
    if kind == 'chef':
        return [
            ('circle', (174, 88, 24), '#ffffff', '#bfd1de'),
            ('circle', (226, 88, 24), '#ffffff', '#bfd1de'),
            ('circle', (200, 76, 28), '#ffffff', '#bfd1de'),
            ('rect', (164, 98, 236, 130, 4), '#ffffff', '#bfd1de'),
            ('circle', (200, 166, 30), '#ecc098', None),
            ('rect', (152, 196, 248, 232, 14), c2, None),
        ]
    raise ValueError(f'Unknown vector kind: {kind}')


def build_svg(topic_id: str, spec: tuple) -> str:
    st = TOPIC_STYLES[topic_id]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 280">',
        f'<rect width="400" height="280" rx="26" fill="{st["bg"]}"/>',
    ]
    if st['motif'] == 'horizon':
        parts.append(f'<ellipse cx="200" cy="245" rx="185" ry="52" fill="{st["accent"]}"/>')
    elif st['motif'] == 'plate':
        parts.append(f'<circle cx="200" cy="144" r="98" fill="{st["accent"]}" stroke="{st["ring"]}" stroke-width="3"/>')
    elif st['motif'] == 'frame':
        parts.append(f'<rect x="44" y="28" width="312" height="224" rx="22" fill="{st["accent"]}" stroke="{st["ring"]}" stroke-width="2.5"/>')
    elif st['motif'] == 'diamond':
        parts.append(f'<polygon points="200,26 322,140 200,254 78,140" fill="{st["accent"]}" stroke="{st["ring"]}" stroke-width="2.5"/>')
    elif st['motif'] == 'halo':
        parts.append(f'<circle cx="200" cy="140" r="96" fill="{st["accent"]}"/>')
        parts.append(f'<circle cx="200" cy="140" r="82" fill="none" stroke="{st["ring"]}" stroke-dasharray="6 5" stroke-width="2.5"/>')
    else:
        parts.append(f'<circle cx="200" cy="140" r="102" fill="{st["accent"]}"/>')

    if spec[0] == 'emoji':
        glyph = html.escape(spec[1])
        parts.append(f'<text x="200" y="192" text-anchor="middle" font-family="Segoe UI Emoji, Apple Color Emoji, Noto Color Emoji" font-size="136">{glyph}</text>')
    else:
        for shp in _vector_shapes_svg_and_pil(spec[1], spec[2], spec[3]):
            kind = shp[0]
            if kind == 'rect':
                x1, y1, x2, y2, r = shp[1]
                fill = shp[2] or 'none'
                stroke = f' stroke="{shp[3]}" stroke-width="5"' if shp[3] else ''
                parts.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" rx="{r}" fill="{fill}"{stroke}/>')
            elif kind == 'circle':
                cx, cy, rad = shp[1]
                fill = shp[2] or 'none'
                stroke = f' stroke="{shp[3]}" stroke-width="7"' if shp[3] else ''
                parts.append(f'<circle cx="{cx}" cy="{cy}" r="{rad}" fill="{fill}"{stroke}/>')
            elif kind == 'polygon':
                pts = ' '.join(f'{x},{y}' for x, y in shp[1])
                fill = shp[2] or 'none'
                stroke = f' stroke="{shp[3]}" stroke-width="5" stroke-linejoin="round"' if shp[3] else ''
                parts.append(f'<polygon points="{pts}" fill="{fill}"{stroke}/>')

    parts.append('</svg>\n')
    return ''.join(parts)


def render_pil_128(topic_id: str, spec: tuple) -> Image.Image:
    """Deterministically rasterize the exact visual card to 128x128 RGB for CV feature extraction."""
    W, H = 400, 280
    st = TOPIC_STYLES[topic_id]
    img = Image.new('RGB', (W, H), st['bg'])
    draw = ImageDraw.Draw(img)

    if st['motif'] == 'horizon':
        draw.ellipse((15, 193, 385, 297), fill=st['accent'])
    elif st['motif'] == 'plate':
        draw.ellipse((102, 46, 298, 242), fill=st['accent'], outline=st['ring'], width=3)
    elif st['motif'] == 'frame':
        draw.rounded_rectangle((44, 28, 356, 252), radius=22, fill=st['accent'], outline=st['ring'], width=3)
    elif st['motif'] == 'diamond':
        draw.polygon([(200, 26), (322, 140), (200, 254), (78, 140)], fill=st['accent'], outline=st['ring'], width=3)
    elif st['motif'] == 'halo':
        draw.ellipse((104, 44, 296, 236), fill=st['accent'])
        draw.ellipse((118, 58, 282, 222), outline=st['ring'], width=3)
    else:
        draw.ellipse((98, 38, 302, 242), fill=st['accent'])

    if spec[0] == 'emoji':
        font = ImageFont.truetype(str(EMOJI_FONT_PATH), 130)
        draw.text((200, 142), spec[1], font=font, anchor='mm', embedded_color=True)
    else:
        for shp in _vector_shapes_svg_and_pil(spec[1], spec[2], spec[3]):
            kind = shp[0]
            if kind == 'rect':
                x1, y1, x2, y2, r = shp[1]
                draw.rounded_rectangle((x1, y1, x2, y2), radius=r, fill=shp[2], outline=shp[3], width=5 if shp[3] else 0)
            elif kind == 'circle':
                cx, cy, rad = shp[1]
                draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=shp[2], outline=shp[3], width=7 if shp[3] else 0)
            elif kind == 'polygon':
                draw.polygon(shp[1], fill=shp[2], outline=shp[3], width=5 if shp[3] else 0)

    return img.resize((128, 128), Image.Resampling.LANCZOS)


def main():
    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    words = catalog['words']
    assert len(words) == 100
    assert EMOJI_FONT_PATH.exists(), f'Emoji font missing: {EMOJI_FONT_PATH}'

    written = 0
    for entry in words:
        wid = entry['id']
        assert wid in VISUAL_SPECS, f'Missing visual spec for {wid}'
        spec = VISUAL_SPECS[wid]
        svg_text = build_svg(entry['topic_id'], spec)
        root = ET.fromstring(svg_text)
        # Ensure zero leaked text nodes other than pure emoji glyph
        for elem in root.iter():
            if elem.tag.endswith('text'):
                assert spec[0] == 'emoji' and elem.text == spec[1]
        out_path = VISUAL_DIR / f'{wid}.svg'
        out_path.write_text(svg_text, encoding='utf-8')
        written += 1

    print(json.dumps({
        'visuals_written': written,
        'emoji_cards': sum(1 for w in words if VISUAL_SPECS[w['id']][0] == 'emoji'),
        'vector_cards': sum(1 for w in words if VISUAL_SPECS[w['id']][0] == 'vector'),
        'zero_leaked_text': True,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
