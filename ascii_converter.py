"""Convertitore frame -> ASCII ANSI 256 colori, vettorizzato, con run-length del colore."""
import cv2
import numpy as np

CHAR_ASPECT_CORRECTION = 2.25
CONVERTER_VERSION = 3

_BLOCK_CHAR = '█'


def compute_ascii_height(src_w: int, src_h: int, width: int) -> int:
    """Altezza in righe ASCII per un frame sorgente src_w x src_h (minimo 1)."""
    return max(1, int(src_h / src_w * width / CHAR_ASPECT_CORRECTION))


def auto_width(src_w: int, src_h: int, term_cols: int, term_rows: int, reserved_rows: int) -> int:
    """Larghezza massima che entra nel terminale (colonne e righe) senza superare la sorgente (minimo 1)."""
    lo, hi = 1, max(1, min(term_cols, src_w))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if compute_ascii_height(src_w, src_h, mid) + reserved_rows <= term_rows:
            lo = mid
        else:
            hi = mid - 1
    return lo


class _Converter:
    """Parte comune dei converter: le sottoclassi definiscono width, height, palette e convert()."""

    def resize(self, frame):
        """Ridimensiona il frame alla griglia di pixel del converter (nearest neighbour)."""
        return cv2.resize(frame, (self.width, pixel_rows(self.height, self.palette)),
                          interpolation=cv2.INTER_NEAREST)

    def convert_frame(self, frame) -> bytes:
        """Ridimensiona e converte un frame sorgente."""
        return self.convert(self.resize(frame))


class AsciiConverter(_Converter):
    """Converte frame BGR in byte UTF-8 con sequenze ANSI; il colore e' emesso solo al cambio."""

    def __init__(self, width: int, height: int, palette: str):
        self.width = width
        self.height = height
        self.palette = palette
        chars = [_BLOCK_CHAR] if palette == 'box' else list(palette)
        n = len(chars)
        if n == 0:
            raise ValueError("La palette non puo' essere vuota")
        # intp: le palette custom possono superare 255 caratteri
        self.char_lut = np.array([int(g / 255.0 * (n - 1)) for g in range(256)], dtype=np.intp)
        self.full_tok = np.empty((216, n), dtype=object)
        for color in range(16, 232):
            for k, ch in enumerate(chars):
                self.full_tok[color - 16, k] = f"\033[38;5;{color}m{ch}".encode("utf-8")
        self.short_tok = np.empty(n, dtype=object)
        for k, ch in enumerate(chars):
            self.short_tok[k] = ch.encode("utf-8")
        self.row_end = b"\033[0m\n"

    def convert(self, resized) -> bytes:
        """Converte un frame gia' ridimensionato (H, W, 3 BGR); nessun '\\n' finale."""
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        color = _color256(resized)
        k = self.char_lut[gray]
        change = np.ones(color.shape, dtype=bool)
        change[:, 1:] = color[:, 1:] != color[:, :-1]
        cells = np.where(change, self.full_tok[color - 16, k], self.short_tok[k])
        return _join_grid(cells, self.row_end)


HALF_CHAR = '▀'


def pixel_rows(height: int, palette: str) -> int:
    """Righe di pixel necessarie per `height` righe di terminale (2 per riga con 'half')."""
    return 2 * height if palette == 'half' else height


def _color256(resized):
    """Codice colore 256 (16..231) per ogni pixel di un frame BGR."""
    b = resized[:, :, 0].astype(np.int16)
    g = resized[:, :, 1].astype(np.int16)
    r = resized[:, :, 2].astype(np.int16)
    return 16 + 36 * np.minimum(5, r // 43) + 6 * np.minimum(5, g // 43) + np.minimum(5, b // 43)


class HalfBlockConverter(_Converter):
    """Converte frame BGR in mezzi blocchi '▀': colore testo = pixel sopra, sfondo = pixel sotto."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.palette = 'half'
        half = HALF_CHAR.encode("utf-8")
        self.full_tok = np.empty((216, 216), dtype=object)
        for top in range(16, 232):
            for bot in range(16, 232):
                self.full_tok[top - 16, bot - 16] = f"\033[38;5;{top};48;5;{bot}m{HALF_CHAR}".encode("utf-8")
        self.short_tok = half
        self.row_end = b"\033[0m\n"

    def convert(self, resized) -> bytes:
        """Converte un frame gia' ridimensionato (2*H, W, 3 BGR); nessun '\n' finale."""
        color = _color256(resized)
        top = color[0::2]
        bot = color[1::2]
        change = np.ones(top.shape, dtype=bool)
        change[:, 1:] = (top[:, 1:] != top[:, :-1]) | (bot[:, 1:] != bot[:, :-1])
        cells = np.where(change, self.full_tok[top - 16, bot - 16], self.short_tok)
        return _join_grid(cells, self.row_end)


_ROW_END = b"\033[0m\n"
# ";ddd" per ogni valore 0..255 e maschera che scarta gli zeri iniziali, letti come
# uint32 per copiare i 4 byte di un canale con un solo indice
_NUM = np.array([list(b";%03d" % v) for v in range(256)], dtype=np.uint8).view(np.uint32).ravel()
_NUM_KEEP = np.array([[True, v >= 100, v >= 10, True] for v in range(256)]).view(np.uint32).ravel()


class _ByteGrid:
    """
    Griglia di celle a larghezza fissa in byte (h righe di w celle + fine riga).

    Ogni cella parte dal modello `cell`; il converter sovrascrive i byte variabili e
    indica in `keep` quali byte emettere: il frame e' la selezione dei byte tenuti.
    Evita gli array di oggetti bytes (una concatenazione Python per cella).
    """

    def __init__(self, h: int, w: int, cell: bytes):
        self.shape = (h, w, len(cell))
        body = w * len(cell)
        self.template = np.empty((h, body + len(_ROW_END)), dtype=np.uint8)
        self.template[:, :body] = np.tile(np.frombuffer(cell, dtype=np.uint8), w)
        self.template[:, body:] = np.frombuffer(_ROW_END, dtype=np.uint8)

    def new(self):
        """Restituisce (buf, keep, celle di buf, celle di keep): le ultime due sono viste (h, w, L)."""
        buf = self.template.copy()
        keep = np.ones(buf.shape, dtype=bool)
        body = buf.shape[1] - len(_ROW_END)
        return buf, keep, buf[:, :body].reshape(self.shape), keep[:, :body].reshape(self.shape)


def _put_rgb(cells, keep, change, pixels, col):
    """Scrive ";R;G;B" da `col`, tenendo le sole cifre significative delle celle `change`."""
    rgb = pixels[:, :, ::-1]
    h, w = rgb.shape[:2]
    cells[:, :, col:col + 12] = _NUM[rgb].view(np.uint8).reshape(h, w, 12)
    keep[:, :, col:col + 12] = (_NUM_KEEP[rgb] * change).view(bool).reshape(h, w, 12)


def _rgb_key(resized):
    """Chiave intera univoca per il colore RGB esatto di ogni pixel (confronto sui 3 canali)."""
    b = resized[:, :, 0].astype(np.int32)
    g = resized[:, :, 1].astype(np.int32)
    r = resized[:, :, 2].astype(np.int32)
    return (r << 16) | (g << 8) | b


def _join_grid(cells, row_end):
    """Unisce la griglia di celle (bytes) in un unico frame, senza '\\n' finale."""
    h, w = cells.shape
    grid = np.empty((h, w + 1), dtype=object)
    grid[:, :w] = cells
    grid[:, w] = row_end
    return b"".join(grid.ravel().tolist())[:-1]


class TrueColorConverter(_Converter):
    """Come AsciiConverter ma con colore 24 bit (ESC[38;2;R;G;Bm), emesso solo al cambio."""

    _SGR = b"\033[38;2;000;000;000m"

    def __init__(self, width: int, height: int, palette: str):
        self.width = width
        self.height = height
        self.palette = palette
        chars = [_BLOCK_CHAR] if palette == 'box' else list(palette)
        n = len(chars)
        if n == 0:
            raise ValueError("La palette non puo' essere vuota")
        self.char_lut = np.array([int(g / 255.0 * (n - 1)) for g in range(256)], dtype=np.intp)
        encoded = [ch.encode("utf-8") for ch in chars]
        size = max(len(e) for e in encoded)
        # Byte UTF-8 di ogni carattere, allineati a sinistra, e maschera dei byte validi
        self.char_bytes = np.array([list(e.ljust(size, b"\0")) for e in encoded], dtype=np.uint8)
        self.char_keep = np.array([[i < len(e) for i in range(size)] for e in encoded])
        self.grid = _ByteGrid(height, width, self._SGR + bytes(size))

    def convert(self, resized) -> bytes:
        """Converte un frame gia' ridimensionato (H, W, 3 BGR); nessun '\\n' finale."""
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        k = self.char_lut[gray]
        key = _rgb_key(resized)
        change = np.ones(key.shape + (1,), dtype=bool)
        change[:, 1:, 0] = key[:, 1:] != key[:, :-1]
        buf, keep, cells, cell_keep = self.grid.new()
        sgr = len(self._SGR)
        cell_keep[:, :, :sgr] = change
        _put_rgb(cells, cell_keep, change, resized, 6)
        cells[:, :, sgr:] = self.char_bytes[k]
        cell_keep[:, :, sgr:] = self.char_keep[k]
        return buf[keep].tobytes()[:-1]


class TrueColorHalfConverter(_Converter):
    """Mezzi blocchi '▀' a colore 24 bit: testo = pixel sopra, sfondo = pixel sotto."""

    _SGR = b"\033[38;2;000;000;000;48;2;000;000;000m"

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.palette = 'half'
        self.grid = _ByteGrid(height, width, self._SGR + HALF_CHAR.encode("utf-8"))

    def convert(self, resized) -> bytes:
        """Converte un frame gia' ridimensionato (2*H, W, 3 BGR); nessun '\\n' finale."""
        key = _rgb_key(resized)
        top_key = key[0::2]
        bot_key = key[1::2]
        change = np.ones(top_key.shape + (1,), dtype=bool)
        change[:, 1:, 0] = (top_key[:, 1:] != top_key[:, :-1]) | (bot_key[:, 1:] != bot_key[:, :-1])
        buf, keep, cells, cell_keep = self.grid.new()
        cell_keep[:, :, :len(self._SGR)] = change
        _put_rgb(cells, cell_keep, change, resized[0::2], 6)
        _put_rgb(cells, cell_keep, change, resized[1::2], 23)
        return buf[keep].tobytes()[:-1]


def make_converter(width: int, height: int, palette: str, truecolor: bool = False):
    """Crea il converter adatto: 'half' -> mezzi blocchi, altrimenti caratteri/'box'; truecolor a 24 bit."""
    if truecolor:
        if palette == 'half':
            return TrueColorHalfConverter(width, height)
        return TrueColorConverter(width, height, palette)
    if palette == 'half':
        return HalfBlockConverter(width, height)
    return AsciiConverter(width, height, palette)
