"""A small local web app for Chronicle: pick recordings, transcribe, name speakers.

It runs on this computer only (127.0.0.1) and opens in the default browser.
"""

from .server import run_ui

__all__ = ["run_ui"]
