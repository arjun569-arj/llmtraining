"""Payer workflows: turn health plan benefit documents into configuration for a target claims system.

Pieces:
  schema    target-system definitions (fields, types, allowed values) and value checking
  docs      reading PDF / Word / text documents page by page
  redact    finding and masking personal data before anything is stored or trained on
  synth     realistic made-up benefit plans for demos and tests (no real plan or member data)
  store     documents and (document, configuration) pairs on disk, imports, training datasets
  translate document -> configuration with a trained adapter; every output is complete and valid
  evaluate  field-by-field accuracy against configurations people made
  review    analyst review of generated configurations; corrections become training data
  registry  which trained adapter is active for each target system
  report    the payer report card
"""
from pathlib import Path


def payer_home(home: Path) -> Path:
    p = Path(home) / "payer"
    p.mkdir(parents=True, exist_ok=True)
    return p
