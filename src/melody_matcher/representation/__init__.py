"""Key- and tempo-invariant contour and sharpened CQT chroma representations."""

from melody_matcher.representation.chroma import (
    extract_chroma_windows,
    extract_multiscale_chroma_query_windows,
    extract_sharpened_chroma,
)
from melody_matcher.representation.windowing import (
    encode_contour_segment,
    extract_contour_windows,
    extract_multiscale_query_windows,
)

__all__ = [
    "encode_contour_segment",
    "extract_chroma_windows",
    "extract_contour_windows",
    "extract_multiscale_chroma_query_windows",
    "extract_multiscale_query_windows",
    "extract_sharpened_chroma",
]
