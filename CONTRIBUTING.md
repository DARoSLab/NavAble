# Contributing

Please open an issue with the command, model/recipe, code revision, environment versions, GPU type, and a minimal error log. Include the checkpoint filename/hash and label order when reporting metric differences. Avoid including API keys or private images in logs.

Keep changes within the relevant component and preserve its upstream compatibility. New recipes should record data sources, initialization, preprocessing, label order, and evaluation class IDs explicitly. A short inference or training startup check is enough for routine integration changes; do not claim paper reproduction from a smoke test.

Before proposing a change:

```bash
pip install 'pytest>=8,<9' numpy Pillow pyyaml
python tools/check_release.py
python -m pytest tests navable_synth_data_collector/navable_synth_data_collector/tests/unit -q
```

Use the bounded model commands in the component guides for changes that affect GPU code. Report what passed and what could not be tested. Full training and Isaac Sim rendering are not part of the CPU CI job.
