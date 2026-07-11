"""
app/plotting.py
================
Small helpers that render matplotlib figures to base64-encoded PNG strings
so they can be embedded directly in Jinja templates via
``<img src="data:image/png;base64,...">`` — no need to write temp files.
"""

from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fig_to_base64(fig, dpi: int = 130) -> str:
    """Render a matplotlib Figure to a base64 PNG data string and close it.

    Args:
        fig: The matplotlib ``Figure`` to render.
        dpi: Output resolution.

    Returns:
        A ``data:image/png;base64,...`` string ready for an ``<img src>``.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"
