# Template: copy this folder for a new method

```bash
cp -R methods/_template methods/<your_method>
```

Folders starting with `_` are ignored by the bench, so this template never runs.

| File | Use |
|---|---|
| `results/<approach>/seqNN.txt` | Way 1: result files made elsewhere. Rename `my_method_v1` and delete `.gitkeep` |
| `approaches.json` | Way 2: `external` command entries, plus combinations with other approaches. Give each entry `"id"`: the number from `python -m bench.run --next-id` |
| `run.py` | Example program for way 2: reads the input folder, writes one pose per frame |
| `method.py` | Way 3: a Python kind inside the bench. Rename the kind `my_method` to something unique |
| `README.md` | Replace with how your method works and what it scored |

Full guide: [methods/README.md](../README.md).
