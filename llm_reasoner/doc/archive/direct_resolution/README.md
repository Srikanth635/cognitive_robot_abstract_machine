# Archive: direct resolution by one model call

Archived on 2026-11-28. These two files are the resolver as it was when the backend
resolved a query by itself: it asked a language model for the value of every open slot in
one call and repaired a refused answer once. Nothing grounded those values, so two runs
could answer differently. The backend now hands the open slots to an orchestrator over
sub-agents instead.

| File | What it is |
|---|---|
| `backend.py` | `LanguageModelBackend` with `_ask` (the ask-and-repair loop), `_judged`, `_broken_conditions`, the `Justification` record, and the fields `client`, `task`, `number_of_candidates`, `max_repairs`, `source_detail`, `candidate_renderer`, `log` and `justifications` |
| `test_resolver.py` | The tests of that backend: 44 test functions, 50 cases with the parametrized ones, all passing when archived |

Everything these files import is still in the package: the prompt builder, the answer
decoder, the rejections, the token naming of candidates, the task text and the client
interface.

## Restoring

1. Copy `backend.py` to `llm_reasoner/src/llm_reasoner/resolver/backend.py`.
2. Copy `test_resolver.py` to `test/llm_reasoner_test/test_resolver.py`.
3. Run `python -m pytest test/llm_reasoner_test`.

To pull back a single method instead, copy it from `backend.py` together with the fields
and imports it reads.
