"""Sanity baseline: the camera never moves. Every real method must beat it by far."""

from bench.base import kind, placeholder


@kind("static")
def static(cfg, rec, ctx):
    return placeholder(rec)
