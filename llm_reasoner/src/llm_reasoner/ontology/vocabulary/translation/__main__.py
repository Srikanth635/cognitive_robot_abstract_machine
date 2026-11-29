"""
Regenerate the Python vocabulary modules from the ontology files.
"""

from __future__ import annotations

from llm_reasoner.ontology.vocabulary.translation.writing import VocabularyWriter

VocabularyWriter.from_shipped_ontologies().write_all()
