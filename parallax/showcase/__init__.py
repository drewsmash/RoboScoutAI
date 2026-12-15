"""Parallax public showcase: a read-only site over published JSON bundles + replay videos.

``scripts/publish_showcase.py`` (local machine) writes the bundles to object
storage; ``showcase.app`` (Railway) only reads them. The data contract is
``showcase/DATA.md``. Nothing in this package imports ``web.*``, torch or
OpenCV, so the deployed image stays small.
"""
