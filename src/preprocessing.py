"""Phase 4: deterministic RGB processing; no augmentation or normalization."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

@dataclass(frozen=True)
class HairSettings:
    kernel_shape: str = 'ellipse'
    kernel_size: int = 13
    threshold: int = 20
    inpaint_radius: float = 3.0
    inpaint_method: str = 'telea'
    line_filter_length: int = 0  # 0 preserves the original mask algorithm

    def __post_init__(self):
        if (not isinstance(self.line_filter_length, int) or
                (self.line_filter_length != 0 and
                 (self.line_filter_length < 3 or self.line_filter_length % 2 == 0))):
            raise ValueError('Line filter length must be 0 or odd and >=3')
        if self.kernel_shape not in ('ellipse', 'rect'):
            raise ValueError('Unsupported kernel shape')
        if not isinstance(self.kernel_size, int) or self.kernel_size < 3 or self.kernel_size % 2 == 0:
            raise ValueError('Kernel size must be odd and >=3')
        if not isinstance(self.threshold, int) or not 1 <= self.threshold <= 254:
            raise ValueError('Threshold must be an integer from 1 to 254')
        if not np.isfinite(self.inpaint_radius) or self.inpaint_radius <= 0:
            raise ValueError('Inpainting radius must be positive and finite')
        if self.inpaint_method not in ('telea','ns'):
            raise ValueError('Unsupported inpainting method')


def validate_rgb(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError('Expected nonempty HxWx3 uint8 RGB image')


def decode_rgb(path):
    # imdecode supports Unicode Windows paths via Python file reading.
    blob = Path(path).read_bytes()
    if not blob:
        raise ValueError(f'Empty image: {path}')
    bgr = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError(f'Unreadable or non-RGB image: {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_rgb(image, size=(224,224)):
    validate_rgb(image)
    h,w = size
    if not isinstance(h,int) or not isinstance(w,int) or min(h,w)<1:
        raise ValueError('Invalid output size')
    return cv2.resize(image, (w,h), interpolation=cv2.INTER_LINEAR)


def hair_mask(image, settings=HairSettings()):
    validate_rgb(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    shape = {'ellipse':cv2.MORPH_ELLIPSE, 'rect':cv2.MORPH_RECT}[settings.kernel_shape]
    k = cv2.getStructuringElement(shape, (settings.kernel_size,)*2)
    response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    _, mask = cv2.threshold(response, settings.threshold, 255, cv2.THRESH_BINARY)
    if settings.line_filter_length:
        mask = retain_linear_mask(mask, settings.line_filter_length)
    return mask


def retain_linear_mask(mask, length):
    """Conservative directional opening: keep only line-supported mask pixels."""
    result = np.zeros_like(mask)
    center = length // 2
    for angle in np.arange(8) * np.pi / 8:
        dx = int(round(center * np.cos(angle)))
        dy = int(round(center * np.sin(angle)))
        kernel = np.zeros((length, length), dtype=np.uint8)
        cv2.line(kernel, (center-dx, center-dy), (center+dx, center+dy), 1, 1)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        result = cv2.bitwise_or(result, opened)
    return cv2.bitwise_and(result, mask)


def remove_hair(image, settings=HairSettings(), return_mask=False):
    validate_rgb(image)
    mask = hair_mask(image, settings)
    if not np.any(mask):
        out = image.copy()
    else:
        method = {'telea':cv2.INPAINT_TELEA,'ns':cv2.INPAINT_NS}[settings.inpaint_method]
        # Inpainting operates per channel, but use explicit RGB/BGR conversion.
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        out = cv2.cvtColor(cv2.inpaint(bgr, mask, settings.inpaint_radius, method), cv2.COLOR_BGR2RGB)
        out[mask == 0] = image[mask == 0]
    return (out, mask) if return_mask else out


def preprocess_rgb(image, mode='standard', settings=None, size=(224,224)):
    if mode == 'standard':
        return resize_rgb(image, size)
    if mode == 'hair_removal':
        if settings is None:
            raise ValueError('Explicit hair-removal settings required')
        return resize_rgb(remove_hair(image, settings), size)
    raise ValueError(f'Unknown preprocessing mode: {mode}')


def load_processed(path, mode='standard', settings=None, size=(224,224)):
    return preprocess_rgb(decode_rgb(path), mode, settings, size)
