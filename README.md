# Vibecoding At NERSC: From Notebook To Perlmutter Job

This repo is a small tutorial for using a coding agent such as Codex or Claude Code to turn a simple single-GPU notebook into a distributed PyTorch training job that runs on Perlmutter.

## What You Will Do

You will ask the agent to:

1. Read and summarize a notebook.
2. Convert the notebook into a normal Python training script.
3. Replace a custom YAML helper with the standard `yaml` library.
4. Add distributed data parallel training across multiple GPUs.
5. Create a Perlmutter Slurm batch script.
6. Submit the job and check the result.

## Prerequisites

- You have access to NERSC and Perlmutter.
- You are in a NERSC environment where a coding agent can access this repo.
- You have a repo or working directory containing the notebook and config files.
- For local smoke tests, load the PyTorch environment first:

```bash
module load pytorch
```

## Suggested Workflow

Open your coding agent in this repo and work through the steps below.

### 1. Ask The Agent To Read The Notebook

Prompt:

```text
read and summarize train_single_gpu.ipynb
```

The agent should inspect the notebook, identify the model, data loader, config, and training loop, and summarize what it does.

### 2. Ask The Agent To Convert The Notebook Into A Script

Prompt:

```text
convert this notebook into a standard python script that can be run with python
```

The agent should create a script like [train_single_gpu.py](./train_single_gpu.py), keeping the logic from the notebook but moving it into a normal `main()` entrypoint.

### 3. Ask The Agent To Use Standard YAML

Prompt:

```text
update the script to use the standard yaml library
```

The agent should remove the dependency on a custom YAML wrapper and load config with `yaml.safe_load`.

### 4. Load The PyTorch Environment And Test The Script

At this point, you can tell the agent that the environment is ready:

Prompt:

```text
I've loaded the nersc pytorch module environment. Try running the script now
```

The agent should run the script, diagnose any environment or runtime issues, and fix them. In this example, that included:

- coercing YAML values like `1E-3` into numeric types
- avoiding `DataLoader` multiprocessing issues in restricted sessions

### 5. Ask For Distributed Data Parallel Training

Prompt:

```text
Next, I want to enable distributed training on multiple GPUs with data parallelism. Create a new version of the script which supports this.
```

The agent should create a new script like [train_multi_gpu.py](./train_multi_gpu.py) that supports:

- `torchrun`
- `DistributedDataParallel`
- `DistributedSampler`
- per-rank local batch sizes derived from a global batch size

### 6. Ask For A Perlmutter Batch Script

Prompt:

```text
Prepare a NERSC style slurm batch script to run this on Perlmutter. Use search to find the current documentation and examples, as well as the suggested software environment setup.
```

The agent should check current NERSC docs, then create a script like [run_perlmutter_multi_gpu.slurm](./run_perlmutter_multi_gpu.slurm).

This is a good example of when browsing matters: queue syntax, launcher patterns, and recommended environment setup can change over time.

### 7. Ask The Agent To Submit The Job

Prompt:

```text
submit it
```

The agent should:

- determine the correct Slurm account if needed
- submit the job with `sbatch`
- return the job ID

### 8. Ask The Agent To Check The Job

Prompt:

```text
check the job
```

or:

```text
check it now
```

The agent should inspect:

- `squeue`
- `scontrol show job`
- stdout and stderr logs

and tell you whether the job is pending, running, failed, or completed.

## Why This Works

The agent can inspect the repo, open files, run commands, and use the web when it needs current NERSC guidance. A simple iterative pattern works well:

1. Give the agent the next concrete task.
2. Let it inspect the code and environment.
3. Let it test the result.
4. Iterate with the next request.

## Running The Final Result Yourself

Single-GPU script:

```bash
module load pytorch
python3 train_single_gpu.py --max-epochs 1
```

Distributed script on one node:

```bash
module load pytorch
torchrun --nproc_per_node=4 train_multi_gpu.py --max-epochs 1
```

Submit to Perlmutter:

```bash
sbatch -A <your-account> run_perlmutter_multi_gpu.slurm
```

Check status:

```bash
squeue -j <jobid>
scontrol show job <jobid>
```

## Notes For Participants

- Ask for the next concrete step, not the whole workflow at once.
- Let the agent debug what it finds.
- If the task depends on current NERSC policies or docs, explicitly tell the agent to search.
- If a command fails because of the environment, tell the agent what changed, for example that you loaded a module.

That is the whole workflow. The value comes from letting the agent do the code reading, editing, testing, and batch-job setup with only light guidance.
