# TUCLAR simulation

Simulation of a UAV team that serves tasks at known sites while communication comes and goes. Each UAV plans for itself. It compares:

- **HTP** (`htn`): hierarchical task planner, no LLM.
- **SPARTAN**: the same planner, with an LLM that fills in what it cannot know. Before the mission it reads the brief to estimate how many
  UAVs each site needs. During the mission it judges whether a task is taken care of by teammates that have gone silent.
- **LLM agent** (`llm`): the LLM chooses every action.

## Setup

```bash
python3 -m venv tuclar && source tuclar/bin/activate
pip install -r requirements.txt
```

The LLM methods need an OpenAI-compatible server, such as [vLLM](https://docs.vllm.ai), in its own environment. `run_experiment.sh` looks for
it at `http://localhost:8000/v1`; set `LLM_BASE_URL` and `MODEL` to use another address or model name.

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --served-model-name NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --trust-remote-code \
  --enable-lora --max-lora-rank 16 --lora-modules cover=/path/to/adapter
```

The last line adds the fine-tuned model under the name `cover`. Only `spartan_ft` and `spartan_during_ft` use it; leave it out for the
other methods. The adapter is not in this repository; `fine_tuning/` shows how it is made.

## Run

```bash
bash run_experiment.sh paper        # the final test: 10 UAVs, 20 rounds of work per task, 100 missions at six values of q
bash run_experiment.sh pilot        # a quick look
bash run_experiment.sh nollm-pilot  # the planners that need no LLM and no GPU
```

Results go to a `results` folder next to the repository, with a summary in `analysis.txt`. Running the same command again fills in missions
that are missing. Methods without an LLM repeat exactly;
the LLM ones vary a little from run to run. All options are explained at the top of `run_experiment.sh`; `python3 main.py --help` lists those of a single run.

| Method | What it is |
|---|---|
| `spartan_ft` | SPARTAN, both stages, fine-tuned model, "covered" from 90% (**the paper's SPARTAN**) |
| `spartan_during_ft` | mid-mission reasoning only, fine-tuned model |
| `spartan_pre` | pre-mission reasoning only |
| `spartan`, `spartan_during` | the same with the original model and solved examples, "covered" from 60% |
| `spartan_rule`, `spartan_during_rule` | control: always "not covered" |
| `spartan_oracle`, `spartan_during_oracle` | control: always the true answer |
| `spartan_stats`, `spartan_during_stats` | control: a statistical model answers |

## Fine-tuning

The model is fine-tuned on one yes / no question: "is this task taken care of without you?" The 60 settings in `fine_tuning/settings.csv`
share no value of team size, work time, outage length, q, area or task counts with the final test. 48 are for training and 12 are held out.

```bash
bash fine_tuning/run_settings.sh questions questions                                  # 1. simulate and log questions (no GPU)
export MODEL_DIR=/path/to/model; export CHAT_TEMPLATE=$MODEL_DIR/chat_template.jinja
torchrun --standalone --nproc-per-node=4 fine_tuning/train.py --data questions --out trained   # 2. train
python3 fine_tuning/export_adapter.py trained/best.pt adapter                         # 3. convert for vLLM
bash fine_tuning/run_settings.sh cutoff cutoff && python3 fine_tuning/choose_cutoff.py cutoff  # 4. choose the cutoff (vLLM running)
```

Step 2 ran in the vLLM environment on four H100 GPUs, in under an hour.

## Files

| File | Content |
|---|---|
| `main.py` | one run or a batch, command-line options, map |
| `environment.py` | tasks, sites and the rules for serving them |
| `agent.py` | UAVs, communication, LLM calls, logs |
| `hybrid_planner.py` | SPARTAN: beliefs, prompts and messages |
| `htn_planner.py`, `htn_hierarchical.py`, `fast_search.c` | the planner; the C file is an optional faster search |
| `brief.py` | mission briefs |
| `coverage_examples_*.json`, `coverage_model*` | solved examples for the original model; the statistical control |
| `seeds_*.txt` | mission sets; `seeds_final.txt` is the final test |
| `analyze_results.py`, `compare_runs.py` | tables from the results |
| `cache/` | map data, so that runs need no internet |
