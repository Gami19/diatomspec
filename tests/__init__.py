"""Tests use an empty card folder of their own, never the user's cards."""
import atexit
import os
import shutil
import tempfile

_cards = tempfile.mkdtemp(prefix="diatomspec_cards_")
os.environ["DIATOMSPEC_CARDS"] = _cards
atexit.register(shutil.rmtree, _cards, ignore_errors=True)
