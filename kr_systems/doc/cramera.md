# Our decisions in CRAMERA

[CRAMERA](https://github.com/AICOR-Solutions/cramera) is the viewer of CRAM. Its tab "Plan resolution" shows which parts of a plan were open and who
answered them. `kr_systems.cramera` fills that tab with what the language model backend decides, while the robot moves beside it.

## Run the demo

An HSR brings the tomato soup from the kitchen island to the dining table. CRAMERA has to be installed in CRAM's environment.

```bash
cramera --no-browser --port 8712                                              # first terminal
export CRAM_CLAUDE_API_KEY=... CRAM_ANSWERS=/path/to/saved/answers CRAM_ASK_NOTHING_NEW=1
python demos/cramera/bring_the_soup.py results                                # second terminal
```

Then open `http://127.0.0.1:8712/?live=http://127.0.0.1:8765&panel=resolutions`. Loading takes about a minute, and the robot needs a few more.
With `CRAM_ASK_NOTHING_NEW` no model is asked, and a made-up key is enough. What has no saved answer stays as CRAM has it, and the tab says so.
Without it, what is not saved is asked, which costs money.

## Show another run

```python
live = LiveVisualization(world=world).start()
decisions = PublishedDecisions(memory=backend.memory, publisher=live.publisher)
carrier.watchers += [live.progress(), decisions]
```

## What the tab shows

| In the tab | From the backend |
|---|---|
| One entry for each action that was offered. One that is tried again with the same values is shown once | `ResolvedValue.offered_in` |
| An open part | each value that was decided, or asked about in vain. What CRAM fills in by itself is left out |
| Who answered | `Answerer`, from the `Basis` of the value |
| The reasons | the basis and `because` |

## Limits

- CRAMERA has no kind of answerer for a language model. Ours are marked as rules, and only their name says that a model was involved.
- How long a decision took is not measured, so the tab says 0 ms.
- Recordings of CRAMERA leave this tab out. It is there only while the run is live.
- The reasons name what was said as `s5` or `s12`, and the tab does not show those statements yet.
