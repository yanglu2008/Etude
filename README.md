# Etude

Etude collects RoboTwin rollouts, uses a vision-language inspector to diagnose failures, and records recovery demonstrations with a privileged simulator agent.

The first-party Python code lives in `src/etude`. The `scripts` directory contains launchers for the VLA and simulator services. `third_party/VLAct` and `third_party/starVLA` are local source snapshots with their upstream licenses.

To run the pipeline, provide RoboTwin at `simulators/RoboTwin/simulator` and the local model assets under `checkpoints/`. Copy `configs/api.example.yaml` to `configs/api.yaml` and fill in the endpoint and credentials for a compatible vision-language API. The service scripts accept `ETUDE_ROOT` and `PYTHON_BIN` overrides for the checkout and Python environment.

The pipeline entry points are `etude.rollout.collect_base_rollouts`, `etude.inspector.causal_inspector`, `etude.rua.rua_agent`, and `etude.rua.think_synthesizer`. To run a module from this checkout, set `PYTHONPATH=src` and use `python -m` with the module name.
