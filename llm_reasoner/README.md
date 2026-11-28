# llm_reasoner

llm_reasoner answers a [krrood](../krrood) entity query language query on a robot action
with a language model. Given an action designator whose fields the query leaves open, it
returns an executable one, and grounds every value it chooses in a knowledge base.

The package is built up one feature at a time and holds only its version so far.
