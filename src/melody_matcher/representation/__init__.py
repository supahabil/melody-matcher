"""Key- and tempo-invariant contour window representation."""

from melody_matcher.representation.windowing import (
    encode_contour_segment,
    extract_contour_windows,
    extract_multiscale_query_windows,
)

__all__ = [
    "encode_contour_segment",
    "extract_contour_windows",
    "extract_multiscale_query_windows",
]
