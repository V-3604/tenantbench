# Runbook: RTX 5070 Ti (Blackwell SM_120) on Windows 11 via WSL2

vLLM and SGLang do not run on native Windows. Engines and the load generator both run inside WSL2; the loadgen sits next to the engine so TTFT measurements never cross the Windows/WSL2 network boundary. Development and unit tests work on native Windows.

Time estimates assume a fast connection. Nothing in this runbook costs money.

## Part A: Windows-side development (5 min)

```powershell
& "C:\Users\kvars\AppData\Local\Programs\Python\Python311\python.exe" -m venv .venv
& ".venv\Scripts\python.exe" -m pip install -e ".[dev]"
& ".venv\Scripts\python.exe" -m pytest -x
```

## Part B: WSL2 engine environment (one-time, 45-90 min)

### B1. WSL2 version (5 min)

WSL 2.7.0+ ships dxgkrnl fixes that make CUDA graph capture work on consumer Blackwell. Without it, vLLM needs `--enforce-eager` and loses significant performance.

```powershell
wsl --version    # want WSL >= 2.7.0
wsl --update
wsl --install -d Ubuntu-24.04   # if no distro yet
```

### B2. Python and vLLM inside WSL2 (15-25 min, ~3 GB download)

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip
python3 -m venv ~/venvs/vllm && source ~/venvs/vllm/bin/activate
pip install --upgrade pip
pip install vllm          # pulls torch cu12x with SM_120 support
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: `True` and `NVIDIA GeForce RTX 5070 Ti`. If vLLM later complains about missing kernels for compute capability 12.0, export `TORCH_CUDA_ARCH_LIST=12.0` before serving and report the version pair in the issue tracker. Known SM_120 landmine: the GPTQ-Marlin path has a negative-scale bug; stick to FP8 weights or AWQ (`awq_marlin`).

Raise the file-descriptor limit for the loadgen (open-loop bursts hold many sockets):

```bash
ulimit -n 65535    # add to ~/.bashrc
```

### B3. Model download (10-30 min, ~9 GB)

```bash
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen3-8B-FP8
```

Qwen3-8B-FP8 is ungated and Apache-2.0. Fallback chain if the FP8 path misbehaves on SM_120: `Qwen/Qwen3-8B-AWQ`, then `Qwen/Qwen3-4B` (BF16, fits 16 GB).

### B4. Serve and smoke-test (5 min)

```bash
vllm serve Qwen/Qwen3-8B-FP8 --port 8000 --gpu-memory-utilization 0.92 \
    --max-model-len 8192 --disable-log-requests
```

In a second WSL shell:

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-8B-FP8", "prompt": "The capital of France is",
  "max_tokens": 8, "temperature": 0, "stream": false}' | head -c 400
```

### B5. tenantbench inside WSL2 (2 min)

```bash
python3 -m venv ~/venvs/tb && source ~/venvs/tb/bin/activate
pip install -e /mnt/c/Users/kvars/Desktop/AESOP/tenantbench
tenantbench --version
```

### B6. Verify engine API behavior (2 min, do once per engine version)

```bash
# ignore_eos must produce exactly max_tokens output tokens:
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-8B-FP8", "prompt": "Hello", "max_tokens": 32,
  "temperature": 0, "ignore_eos": true, "stream": false}' | python3 -c \
  "import json,sys; u=json.load(sys.stdin)['usage']; assert u['completion_tokens']==32, u; print('ignore_eos ok')"

# priority must be accepted when --scheduling-policy priority is set (rerun the server with that flag first):
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' -d '{"model": "Qwen/Qwen3-8B-FP8", "prompt": "Hi",
  "max_tokens": 4, "priority": 0, "stream": false}'   # want 200
```

## Part C: MVP measurement plan (~2 h GPU time, run unattended)

Capacity probe first (10-20 min), then three scenarios, three seeds each, on the FCFS config:

```bash
tenantbench probe --engine configs/engines/vllm.toml --out results/capacity/vllm-fcfs

tenantbench run --scenario configs/scenarios/fair_share.toml \
    --engine configs/engines/vllm.toml --capacity-file results/capacity/vllm-fcfs/capacity.json --trials 3
tenantbench run --scenario configs/scenarios/victim_baseline.toml \
    --engine configs/engines/vllm.toml --capacity-file results/capacity/vllm-fcfs/capacity.json --trials 3
tenantbench run --scenario configs/scenarios/noisy_neighbor.toml \
    --engine configs/engines/vllm.toml --capacity-file results/capacity/vllm-fcfs/capacity.json --trials 3

tenantbench analyze \
    --run results/noisy_neighbor/vllm-fcfs/seed0_* \
    --baseline results/victim_baseline/vllm-fcfs/seed0_* \
    --out report_noisy.md --plots
```

Each scenario run is 600 s plus drain, about 10.5 min; 9 runs plus the probe is roughly 2 hours. Use `--limit 100 --total-rps 2` for a 1-minute smoke run before committing to the full plan. `--dry-run` prints the request plan without touching the server.

## Part D: after MVP (priority and SGLang)

1. Restart vLLM with `--scheduling-policy priority`, re-probe (`configs/engines/vllm_priority.toml`), rerun `slo_mix` with both engine configs.
2. SGLang: `pip install "sglang[all]"` in a fresh venv (~15 min), verify `ignore_eos` and the priority field name per B6, then mirror the matrix. Update `configs/engines/sglang.toml` if the field name differs.
