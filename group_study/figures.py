"""Titled multi-panel figures for the four notebooks (display only, no image processing)."""
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

FILTERS = {'diffusion': 'Anisotropic diffusion', 'median': 'Median', 'bilateral': 'Bilateral',
           'nlm': 'Non-local means', 'guided': 'Guided filter', 'Gaussian': 'Gaussian',
           'homomorphic': 'Homomorphic', 'butterworth': 'Butterworth low-pass', 'unenhanced': 'Unenhanced'}
INK = '#102c42'
TEAL = '#006e69'


def method_name(name):
    """Readable name of an enhancement path such as 'nlm+CLAHE'."""
    return ' + '.join(FILTERS.get(part, part) for part in name.split('+'))


@lru_cache(maxsize=80)
def font(size, bold=True):
    """Load a bold or regular TrueType font, falling back to the default font."""
    for name in (('arialbd.ttf','DejaVuSans-Bold.ttf') if bold else ('arial.ttf','DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(draw, xy, label, width, size, fill=INK, bold=True, anchor='lm'):
    """Draw a label, shrinking the font until it fits the width."""
    face = font(size, bold)
    while draw.textlength(label, font=face) > width and size > 11:
        size -= 1
        face = font(size, bold)
    draw.text(xy, label, font=face, fill=fill, anchor=anchor)


def labelled_panel(name, data):
    """Return one titled image for on-screen display and multi-panel figures."""
    canvas = Image.new('RGB', (512, 552), 'white')
    text(ImageDraw.Draw(canvas), (256,20), name, 502, 21, 'black', bold=False, anchor='mm')
    image = Image.fromarray(data).convert('RGB')
    if image.size != (512,512):
        image = image.resize((512,512),Image.Resampling.NEAREST)
    canvas.paste(image,(0,40))
    return canvas


def figure(panels):
    """Centre each method above its image. Six panels form two rows of three."""
    cols = 3 if len(panels) == 6 else len(panels)
    rows = len(panels) // cols
    gap = 40 if rows == 2 else 16
    canvas = Image.new('RGB', (cols*512 + (cols-1)*gap + 24, rows*552 + 12), 'white')
    for i, (name, data) in enumerate(panels):
        row, col = divmod(i, cols)
        canvas.paste(labelled_panel(name, data), (12+col*(512+gap), row*552))
    return canvas
