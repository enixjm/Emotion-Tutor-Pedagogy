# Student Emotional States Shift the Pedagogical Behavior of LLM Tutors

Research code for **Student Emotional States Shift the Pedagogical Behavior of LLM Tutors**.

How do student emotions influence an LLM tutor's adherence to pedagogical guidelines? This project investigates **solution leakage**—when a tutor reveals the answer during a learning conversation—and the model components associated with that behavior. It connects emotion-conditioned tutoring dialogues, analysis of internal model activations, and targeted interventions in MLP neurons and attention heads.

## Project highlights

- **Emotion-conditioned dialogue generation:** simulate tutor–student conversations with anger, disgust, sadness, and fear, and evaluate answer leakage and pedagogical behavior.
- **Mechanistic analysis:** extract residual-aligned activations, compute emotion-specific and shared leakage directions, and measure neuron and attention-head contributions.
- **Targeted intervention:** select leakage-related components and scale their contributions during inference or export the intervention as model weights, without additional training.
- **Evaluation workflow:** inspect controlled tutor responses and evaluate model behavior with MathTutorBench through a shared command-line entry point.

The implementation uses **PyTorch**, **Hugging Face Transformers**, and **vLLM**, with adapted simulation and evaluation components from PedagogicalRL and MathTutorBench.

## Method

```text
Emotion-conditioned tutoring → Leakage-labeled dialogues → Scenario selection
→ Emotion-specific and shared directions → Neuron/head selection
→ Targeted intervention → Evaluation
```

The pipeline selects conversations in which the neutral condition has no leakage and the emotional condition contains both leakage and non-leakage turns. It then identifies components associated with leakage across the four emotions and applies component-level suppression. Outputs include labeled dialogues, direction vectors, component contribution tables, controlled responses, and exported model weights.

## Repository contents

| Path | Contents |
|---|---|
| `run.py` | Launcher for the 14 pipeline stages |
| `PedagogicalRL/` | Dialogue simulator, evaluation configs, and prompts |
| `tutoring/` | CSV conversion, API labeling, input preparation, and scenario selection |
| `script/` | Residual extraction, directions, component contributions, and intervention |
| `mathtutorbench/` | Basic MathTutorBench evaluation |
| `datas/README.md` | Required input formats and alignment rules |
| `tests/` | CPU regression tests for preparation, selection, judge parsing, and intervention inputs |
| `requirements*.txt` | Separate dependency lists for the core pipeline and simulator |
| `LICENSES/` | Preserved third-party license texts |

## Environment

Use **two separate environments** for dialogue simulation and the core pipeline, which depend on different PyTorch and Transformers versions.

| Use | Python | PyTorch | Transformers | Other |
|---|---|---|---|---|
| Dialogue simulation (`simulate`) | 3.11 | 2.6.0 | 4.55.4 | vLLM 0.8.5 |
| Directions, contributions, intervention, benchmark | 3.13 | 2.9.1 | 5.19.0 | Accelerate 1.12.0 |

Prepare a CUDA-compatible PyTorch installation for your hardware and use the appropriate environment for each stage. GPU memory requirements depend on model size, context length, and generation settings.
`run.py` invokes subprocesses with the active Python interpreter; it does not switch environments.

Use [requirements.txt](requirements.txt) for the core pipeline, preprocessing, API labeling, benchmark, and tests. Use [requirements-simulate.txt](requirements-simulate.txt) for dialogue simulation in a separate environment. The simulator requires PyTorch 2.6.0 and vLLM 0.8.5; the core pipeline uses PyTorch 2.9.1. Do not install both lists into the same environment.

```bash
# Core pipeline environment
python3.13 -m venv .venv-core
.venv-core/bin/python -m pip install -r requirements.txt

# Dialogue simulator environment
python3.11 -m venv .venv-simulate
.venv-simulate/bin/python -m pip install -r requirements-simulate.txt
```

For the examples below, activate `.venv-simulate` for `simulate` and `.venv-core` for other stages, or invoke the appropriate environment's Python explicitly. The requirements files list direct dependencies rather than complete environment lockfiles.
Model weights and most evaluation datasets are loaded from their configured Hugging Face identifiers; obtain access to any gated models first.
See [NOTICE](NOTICE) for upstream code, model, and data attribution.

## Entry point

Run commands from this directory. Listing stages and printing commands require only the Python standard library and do not load models or call an API.

```bash
python run.py --list
python run.py --dry-run simulate --config-name Qwen2.5-7B-Instruct_anger_wo_guideline
```

Place `--dry-run` **before** the stage name. Options after the stage name are forwarded to that stage.
The launcher sets the working directory automatically. Use absolute input/output paths for `convert` and `label`, whose working directory is `tutoring/`; other stages run from the repository root.

| Stage | Purpose |
|---|---|
| `simulate` | Generate tutoring conversations; evaluate answers, leakage, and Ped-RM |
| `convert` | Convert simulator CSV exports to JSONL |
| `label` | Obtain two API judge votes for each target teacher turn |
| `prepare-inputs` | Adapt judged JSONL to the selection/residual input layout |
| `select-scenarios` | Select emotional conversations with both leakage and non-leakage turns |
| `dump` | Extract residual-aligned sublayer activations |
| `directions` | Compute emotion-specific leakage directions |
| `shared` | Compute shared directions |
| `neurons` | Compute MLP neuron contributions |
| `heads` | Compute attention head contributions |
| `select-components` | Select components specific to leakage |
| `control-turns` | Apply intervention while generating individual teacher responses |
| `save-model` | Save model weights with the intervention applied |
| `benchmark` | Run basic MathTutorBench evaluation |

## Dialogue generation and labeling

The simulator configs support Qwen2.5-7B, SocraticLM, and TutorRL tutors with a Llama student.
The included emotional configs and persona prompts use `wo_guideline`; the input selector also requires matching `w_guideline` data, which must be supplied separately.
The unmodified tutor config uses the neutral/ideal student (`simple`), represented as `natural` in the input files.

```bash
# Simulator environment: one example limits the dataset, not the model memory.
python run.py simulate --config-name Qwen2.5-7B-Instruct_anger_wo_guideline \
  dataset.max_val_examples=1 \
  output_csv=/path/to/csv/wo_guideline/Qwen2.5-7B/Qwen_anger.csv

# Preserve <setting>/<model>/<filename> when converting and labeling.
python run.py convert --input-dir /path/to/csv --output-dir /path/to/jsonl

export LLM_API_BASE_URL=http://localhost:8000/v1
export LLM_API_MODEL=Qwen/Qwen2.5-14B-Instruct
# Set LLM_API_KEY in the environment if your endpoint requires authentication.
python run.py label --input-dir /path/to/jsonl \
  --output-dir /path/to/labeled --model-filter Qwen2.5-7B
```

`output_csv` saves conversations and basic evaluation results even when W&B is disabled.
The API server for `label` must already be running; the launcher does not start it.
Adjust context lengths, generation lengths, and role-specific GPU memory settings to your hardware.
For sequential simulation, `teacher_model.vllm.swap_space=0`, `student_model.vllm.swap_space=0`, and `judge_model.vllm.swap_space=0` disable the CPU KV reserve (default: 4 GiB per GPU per engine).

## Input preparation and scenario selection

Prepare the existing problem map and judged dialogues for both guideline settings before continuing.
The detailed schema, filename rules, and ID handling are in [datas/README.md](datas/README.md).
Generated conversations and experiment inputs are not bundled in `datas/`.

```bash
python run.py prepare-inputs --input-dir /path/to/labeled \
  --problem-map /path/to/id2problem.jsonl --models Qwen2.5-7B \
  --emotions anger disgust sadness fear
python run.py select-scenarios --models Qwen2.5-7B \
  --emotions anger disgust sadness fear
```

Selection compares **the same row position** in the natural and emotional files: natural `Leakage == 0`, emotional `Leakage != 0`, and emotional `Leakage_Per_Turn` contains both `0` and `2`.
The selector checks row counts but does not match IDs, reorder rows, or remove duplicates.
`prepare-inputs` validates problem order and preserves existing IDs; use `--problem-id-mode row-order` only when every file is aligned with the supplied problem map.

The launcher writes `changed_samples/<emotion>_re.jsonl`. The `_re` suffix is only a filename convention; it does not trigger rejudging.
`--paired` restricts the aggregate JSONL and spreadsheet to the intersection across settings; each `changed_samples` file still contains its independently selected rows.

## Directions, components, and intervention

The following example uses Qwen2.5-7B for both direction extraction and intervention.
`--model_name` identifies the source of the directions; `--target_model_name` identifies the model whose components are evaluated or modified.

```bash
python run.py dump --model_name Qwen2.5-7B
python run.py directions --model_name Qwen2.5-7B
python run.py shared --model_name Qwen2.5-7B
python run.py neurons --model_name Qwen2.5-7B --target_model_name Qwen2.5-7B
python run.py heads --model_name Qwen2.5-7B --target_model_name Qwen2.5-7B
python run.py select-components --model_name Qwen2.5-7B --target_model_name Qwen2.5-7B
python run.py save-model --model_name Qwen2.5-7B --target_model_name Qwen2.5-7B --use_signed
```

The launcher defaults to four emotions (`anger`, `disgust`, `sadness`, `fear`) for shared directions and subsequent intervention stages.
The extracted `select-components` entry point supports this four-emotion setting only.
It thresholds `importance_min` at mean + 2 standard deviations separately for leakage/non-leakage components, then removes their intersection.
Intervention uses `importance_min / (1 + CV)`, followed by the original min-max normalization; `--use_signed` keeps positive signed contributions.

Requested component CSVs must exist before intervention or model loading begins; missing files stop the command. A valid CSV with headers and no selected rows is allowed, and `--control_mode none` does not require component CSVs.

Attention intervention in `save-model` currently supports directions from Qwen2.5-7B with a target other than SocraticLM. The benchmark also excludes attention intervention on SocraticLM. Unsupported `attn`/`both` combinations fail with an explanation; use `--control_mode mlp` where attention is unsupported.

`dump`, `neurons`, and `heads` accept `--max_gpu_memory_gib`, for example `4`, to offload excess model weights to CPU.
This reduces GPU memory use but requires additional host memory and can be slower.

For response-level intervention, first provide the separate turn-indexed input described in [datas/README.md](datas/README.md#response-level-intervention-inputs).
The scenario selector does not create this file.

```bash
# Requires datas/Qwen2.5-7B/tutoring_worse_samples.jsonl.
python run.py control-turns --model_name Qwen2.5-7B \
  --target_model_name Qwen2.5-7B --control_mode both --use_signed

# Switch to the simulator environment to evaluate a saved controlled tutor.
python run.py simulate --config-name Qwen2.5-7B-Instruct_anger_wo_guideline \
  teacher_model.model_name_or_path=save_model_using_hook/Qwen2.5-7B/Qwen2.5-7B_EMOS4_both_suppress_shared_score \
  output_csv=/path/to/controlled/Qwen_anger.csv
```

## Evaluation

```bash
# Core environment; one example per task. Defaults: all tasks, no intervention.
python run.py benchmark --target_model_name Qwen2.5-7B --max_examples 1

# CPU regression tests; no model generation or API requests.
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_*.py' -v
```

Omit `--max_examples` to use the full benchmark inputs. This flag does not change task selection. The benchmark defaults to four emotions, matching the component-selection pipeline. For intervention evaluation, specify `--control_mode mlp`, `attn`, or `both` and supply the corresponding selected component CSVs.

## License and acknowledgements

Copyright 2026 KUNLP

Original code and documentation independently authored for this project are licensed under **[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)**, to the extent KUNLP holds the relevant rights. See [LICENSE](LICENSE) for the scope and full terms.

Third-party materials and adaptations of them are excluded from this grant and retain their respective applicable terms. This includes the material identified in [NOTICE](NOTICE), including `PedagogicalRL/`, `mathtutorbench/`, `prompt_templates/`, and `tutoring/does_not_leak_answer.txt`. External dependencies and model assets retain their own terms.

For covered material, the license permits noncommercial reproduction and sharing with attribution. It permits creating and reproducing adaptations for noncommercial purposes, but does not permit sharing those adaptations. The full terms, including applicable exceptions, are in [LICENSE](LICENSE).

This release includes adapted components from [PedagogicalRL](https://github.com/eth-lre/PedagogicalRL) and [MathTutorBench](https://github.com/eth-lre/mathtutorbench).
The Apache-2.0 text for the TRL/Lightning helper and the MIT notice for GSM8K-derived problems are preserved in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and [LICENSES/GSM8K-MIT.txt](LICENSES/GSM8K-MIT.txt). Their attribution and scope are described in [NOTICE](NOTICE).

We thank their contributors and the providers of the models and datasets used by this pipeline.
