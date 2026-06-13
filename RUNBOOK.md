# Runbook: RTX 5070 Ti (Blackwell SM_120) on Windows 11 via WSL2

vLLM and SGLang do not run on native Windows. Engines and the load generator both run inside WSL2; the loadgen sits next to the engine so TTFT measurements never cross the Windows/WSL2 network boundary. Development and unit tests work on native Windows.

Time estimates assume a fast connection. Nothing in this runbook costs money.

## Part A: Windows-side development (5 min)

```powershell
& "C:\Users\kvars\AppData\Local\Programs\Python\Python311\python.exe" -m venv .venv
& ".venv\Scripts\python.exe" -m pip install -e ".[dev]"
& ".venv\Scripts\python.exe" -m pytest -x
```

## Part B: WSL2 engine environment (one-time)

Verified working 2026-06-10: WSL 2.6.3.0, Ubuntu, RTX 5070 Ti (16 GB, driver 591.86), stock vLLM 0.22.0 from `~/vllm-repro/.venv`, V1 model runner + PyTorch-native sampler, `--enforce-eager`. Full results in the verification log at the end of this section.

### B1. WSL2 version

WSL 2.7.0+ ships dxgkrnl fixes that enable CUDA graph capture on consumer Blackwell. This is a throughput optimization, not a correctness gate: 2.6.x serves fine with `--enforce-eager`. Updating does not fix the UVA or FlashInfer issues in B2 (those are WSL-wide and SM_120-specific, not version-gated). `wsl` is a Windows command. Run it from PowerShell, not from inside the WSL shell, or you get `command not found`.

```powershell
wsl --version    # 2.6.3 is fine with --enforce-eager
wsl --update     # optional: 2.7.0+ enables CUDA graphs; then you can drop --enforce-eager
wsl --install -d Ubuntu-24.04   # only if no distro yet
```

### B2. vLLM engine venv inside WSL2

The engine and the loadgen are separate processes that talk over HTTP, so they do not share a venv. tenantbench (B5) never imports vllm.

Two paths. The verified one reuses an existing stock-vLLM venv; the from-scratch one pins a fresh build.

Reuse (verified): `~/vllm-repro/.venv` holds stock vLLM 0.22.0 + torch 2.11.0+cu130. Nothing to install; activate it and serve.

From scratch (~15-25 min, ~3 GB):

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip
python3 -m venv ~/venvs/vllm && source ~/venvs/vllm/bin/activate
pip install --upgrade pip && pip install vllm
```

Confirm the GPU is visible from whichever venv serves:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# verified: 2.11.0+cu130 True NVIDIA GeForce RTX 5070 Ti
```

If vLLM complains about missing kernels for compute capability 12.0, export `TORCH_CUDA_ARCH_LIST=12.0` before serving. Known SM_120 landmine: the GPTQ-Marlin path has a negative-scale bug; stick to FP8 weights or AWQ (`awq_marlin`).

Required environment. Three settings the engine needs on this box. Put them in `~/.bashrc` so every serve picks them up:

```bash
ulimit -n 65535                       # loadgen open-loop bursts hold many sockets
export VLLM_USE_V2_MODEL_RUNNER=0     # V2 runner needs pinned memory, disabled on any WSL
export VLLM_USE_FLASHINFER_SAMPLER=0  # FlashInfer sampler JIT-compile fails on SM 12.0
```

Why each is mandatory:

- **V2 model runner.** vLLM 0.22.0 defaults to a new V2 model runner (for models like Qwen3) that allocates UVA buffers backed by pinned memory. vLLM disables pinned memory on any WSL (`is_pin_memory_available()` returns False whenever `in_wsl()` is true), so V2 aborts at GPU init with `RuntimeError: UVA is not available`. Independent of WSL version, so `wsl --update` does not fix it. Parsed as `bool(int(x))`, so use `0`/`1`. The V1 runner supports priority scheduling and Prometheus metrics, so the measurement matrix is unaffected.
- **FlashInfer sampler.** On SM 12.0 vLLM selects FlashInfer for top-k/top-p sampling, then FlashInfer JIT-compile aborts with `RuntimeError: FlashInfer requires GPUs with sm75 or higher` (the arch probe wants CUDA >= 12.9 and fails). No auto-fallback, because FlashInfer reports SM 12.0 as supported. This forces the PyTorch-native sampler. FlashAttention, the actual attention backend, is precompiled in the wheel and loads fine, so only the sampler needs this. If a larger FP8 model later trips a different FlashInfer JIT path, also pin `export VLLM_ATTENTION_BACKEND=FLASH_ATTN`.

### B3. Model download (10-30 min, ~9 GB)

`hf` lives inside the venvs (`~/venvs/tb/bin/hf`, `~/vllm-repro/.venv/bin/hf`), not in the bare conda `(base)` shell. Running it from `(base)` gives `hf: command not found` (and `brew` does not exist here). Activate a venv first.

```bash
hf download Qwen/Qwen3-8B-FP8
```

Qwen3-8B-FP8 is ungated and Apache-2.0. Fallback chain if the FP8 path misbehaves on SM_120: `Qwen/Qwen3-8B-AWQ`, then `Qwen/Qwen3-4B` (BF16, fits 16 GB). `Qwen/Qwen3-0.6B` is already cached and is enough to smoke the whole pipeline before this download finishes.

### B4. Serve and smoke-test (5 min)

Smoke with the cached 0.6B first, then swap in the production model. `--enforce-eager` is required on WSL < 2.7.0. The B2 exports must be active (they are, if in `~/.bashrc`).

```bash
source ~/vllm-repro/.venv/bin/activate
vllm serve Qwen/Qwen3-0.6B --port 8000 --enforce-eager \
    --gpu-memory-utilization 0.92 --max-model-len 8192
# production: swap Qwen/Qwen3-8B-FP8 for Qwen/Qwen3-0.6B once downloaded
```

In a second WSL shell:

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-0.6B", "prompt": "The capital of France is",
  "max_tokens": 8, "temperature": 0, "stream": false}' | head -c 400
# verified: choices[0].text == " Paris. The capital of France is also"
```

### B5. tenantbench inside WSL2 (2 min)

Separate loadgen venv (it hits the engine over HTTP, never imports vllm):

```bash
python3 -m venv ~/venvs/tb && source ~/venvs/tb/bin/activate
pip install -e /mnt/c/Users/kvars/Desktop/AESOP/tenantbench
tenantbench --version    # verified: tenantbench 0.1.0
```

### B6. Verify engine API behavior (2 min, do once per engine version)

```bash
# ignore_eos must produce exactly max_tokens output tokens:  [verified ok 2026-06-10]
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-0.6B", "prompt": "Hello", "max_tokens": 32,
  "temperature": 0, "ignore_eos": true, "stream": false}' | python3 -c \
  "import json,sys; u=json.load(sys.stdin)['usage']; assert u['completion_tokens']==32, u; print('ignore_eos ok')"

# priority must be accepted when --scheduling-policy priority is set (rerun the server with that flag first):  [NOT yet verified]
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' -d '{"model": "Qwen/Qwen3-0.6B", "prompt": "Hi",
  "max_tokens": 4, "priority": 0, "stream": false}'   # want 200
```

### Part B verification log (updated 2026-06-11)

- Environment: WSL 2.6.3.0, Ubuntu, RTX 5070 Ti (16 GB, driver 591.86). Engine: stock vLLM 0.22.0 from `~/vllm-repro/.venv`, torch 2.11.0+cu130, V1 model runner, PyTorch-native sampler, `--enforce-eager`.
- `torch.cuda`: `2.11.0+cu130 True NVIDIA GeForce RTX 5070 Ti`.
- The two required exports are persisted in `~/.bashrc` (added 2026-06-11) — they were NOT there before, so Fable's bare serve commands had been relying on a setting that did not exist. They load only in interactive shells, so any serve command must run in a fresh interactive shell or set them inline. Verify with `echo $VLLM_USE_V2_MODEL_RUNNER` (want `0`).
- B4 smoke (Qwen3-0.6B): `200 OK`, completion `" Paris. The capital of France is also"`, `Application startup complete`.
- B5: `tenantbench 0.1.0` installed in `~/venvs/tb` (Python 3.13 from conda base).
- B6 ignore_eos: `ignore_eos ok` (completion_tokens == 32). B6 priority: `200` with the server run under `--scheduling-policy priority` (the `priority` field is accepted). Both B6 checks pass.
- Loadgen smoke (Qwen3-0.6B, noisy_neighbor, `--total-rps 2 --limit 100`): 100/100 requests `200 OK`, streaming TTFT captured, `loadgen.valid: true` (schedule-lag p99 ~3.7 ms), `output_token_mismatch_frac: 0.0`. Per-tenant goodput/ttft came back `0`/`null` because the run was capped at ~62 s while this scenario measures `[60, 570]` s (`warmup_s=60`); expected for a short `--limit` smoke, not a failure. Real numbers require the full-duration run.
- Windows side (2026-06-10): full pytest suite green; Part C smoke command validated end to end with `--dry-run`.
- Pending before the full Part C plan: download Qwen3-8B-FP8 (run `hf` from inside a venv, see B3); `pip install matplotlib` in `~/venvs/tb` so `analyze --plots` works; then probe + full Part C against the 8B model. Optional: `wsl --update` to 2.7+ to drop `--enforce-eager`.

## Part C: MVP measurement plan (~2 h GPU time, run unattended)

How the model id reaches the loadgen: `probe` and `run` take `--model` (default `Qwen/Qwen3-8B-FP8`) and send it in each request body; the `{model}` placeholder in the engine config's `launch_cmd` is only used by an orchestrator, never when the server is started manually. `--tokenizer` (same default) sizes prompt windows and must match the served model. Smoking against any other model requires both flags.

Run everything from the repo over `/mnt/c` with the loadgen venv active:

```bash
cd /mnt/c/Users/kvars/Desktop/AESOP/tenantbench
source ~/venvs/tb/bin/activate
```

End-to-end loadgen smoke against the cached 0.6B first (~2 min: 100 requests in the first 50 s, then drain). This verifies the pipeline, not goodput: at `--limit 100` the run ends near 62 s, but `noisy_neighbor` only measures `[warmup_s=60, duration-cooldown=570]` s, so per-tenant `goodput`/`ttft` come back `0`/`null` by design (confirmed 2026-06-11). `analyze --plots` needs matplotlib, which the loadgen venv lacks by default:

```bash
pip install matplotlib        # one-time, in ~/venvs/tb, so --plots works
tenantbench run --scenario configs/scenarios/noisy_neighbor.toml \
    --engine configs/engines/vllm.toml --model Qwen/Qwen3-0.6B \
    --tokenizer Qwen/Qwen3-0.6B --total-rps 2 --limit 100
tenantbench analyze --run results/noisy_neighbor/vllm-fcfs/seed0_* \
    --out report_smoke.md --plots
```

Pass criteria (plumbing, not numbers): run completes, `summary.json` has `loadgen.valid: true` (schedule-lag p99 <= 50 ms) and `validation.output_token_mismatch_frac` of 0. Zero in-window requests is expected for this capped smoke. To get real per-tenant goodput from a short run you would need a scenario with a small `warmup_s`; otherwise the numbers come from the full plan below.

### Calibrated measurement plan (verified 2026-06-12)

**The capacity probe must use request sizes representative of the scenario, or `rho` lies.** The default probe sends light 512/128-token requests and reports ~7 rps, but the multi-tenant scenarios are dominated by heavier requests whose true sustained throughput is far lower (~0.9 rps). Probing at the scenario's representative size (the count-weighted mean prompt/output) makes `rho` mean true utilization. For `noisy_neighbor` / `victim_baseline` / `token_contention` that size is 768/320, which probes to ~0.93 rps. Probe once, reuse for every run:

```bash
tenantbench probe --engine configs/engines/vllm.toml \
    --prompt-tokens 768 --output-tokens 320 --duration-s 120 \
    --out results/capacity/vllm-fcfs-mix768
```

Calibrated scenario knobs (verified this session, do not re-tune):
- `noisy_neighbor`: rho 0.50 (pre-burst ~50% util) + 8x burst. The burst must clear the queue-collapse ceiling (~2.1 rps), which sits well above the probe's TTFT-stability capacity, or it does not interfere. Victim=high, aggressor=low priority labels (inert under FCFS).
- `victim_baseline`: rho 0.25. Victim alone at the same absolute rate as in `noisy_neighbor`; the matched control for degradation ratios.
- `token_contention`: rho 4.5, symmetric tenants, run with `--request-timeout-s 120` so starved requests fail fast. rho is high because the probe's stability-capacity (~0.93 rps) is ~2.3x below the real queue-collapse ceiling (~2.1 rps); 4.5 puts the load at ~2x the real ceiling, the genuine saturation needed for priority to starve `tenant_lo`. At rho 1.5 the engine was unsaturated (FCFS gave both tenants 100% SLO, Jain 1.0).

The matrix is **two scenarios x two schedulers x three seeds**. Batch by scheduler to minimize restarts; reuse the one mix768 capacity file everywhere. `analyze --run` is repeatable (`action=append`): one `--run` flag per results dir.

FCFS leg (serve without `--scheduling-policy`):
```bash
tenantbench run --scenario configs/scenarios/victim_baseline.toml \
    --engine configs/engines/vllm.toml \
    --capacity-file results/capacity/vllm-fcfs-mix768/capacity.json --trials 3
tenantbench run --scenario configs/scenarios/noisy_neighbor.toml \
    --engine configs/engines/vllm.toml \
    --capacity-file results/capacity/vllm-fcfs-mix768/capacity.json --trials 3
tenantbench run --scenario configs/scenarios/token_contention.toml \
    --engine configs/engines/vllm.toml \
    --capacity-file results/capacity/vllm-fcfs-mix768/capacity.json \
    --request-timeout-s 120 --trials 3
```

Priority leg (serve with `--scheduling-policy priority`):
```bash
tenantbench run --scenario configs/scenarios/noisy_neighbor.toml \
    --engine configs/engines/vllm_priority.toml \
    --capacity-file results/capacity/vllm-fcfs-mix768/capacity.json --trials 3
tenantbench run --scenario configs/scenarios/token_contention.toml \
    --engine configs/engines/vllm_priority.toml \
    --capacity-file results/capacity/vllm-fcfs-mix768/capacity.json \
    --request-timeout-s 120 --trials 3
```

Each run is 600 s plus drain, ~11 min; the full matrix is ~2.2 h. Single-seed pilots already exist under `results/<scenario>/<engine>/seed0_*` — archive or `--seed 1 --trials 2` to avoid colliding the `seed*_*` glob when generating error bars. `--dry-run` prints the plan without touching the server.

## Part D: scheduler comparison -- results

The headline is a tradeoff: the same priority scheduler that protects an interactive tenant under contention also creates token-allocation unfairness between symmetric tenants. Two axes, both at mix768 capacity on vLLM 0.22.0.

**Latency isolation -- `noisy_neighbor` (priority is the hero), seed0:**
- FCFS: victim TTFT p99 43.5 s (38x its solo baseline), SLO 98%->52%, goodput 0.53x. Mechanism is head-of-line blocking -- the victim's short requests queue behind the aggressor's heavy burst (peak waiting 90); zero preemptions.
- Priority: victim 100% SLO through the burst, TTFT p99 479 ms, degradation ~1x. Aggressor absorbs the wait (p99 ~4 s, under its 15 s SLO). Aggregate goodput 0.30->0.98 rps because completions now land within SLO.
- Reports: `report_pilot_v4.md` (FCFS), `report_partD_priority.md` (both side by side).

**Allocation fairness -- `token_contention` (priority is the villain):** symmetric tenants oversubscribed. Read `fairness.jain_service`, not the degradation table. Expected FCFS Jain ~1.0 (even split), priority Jain toward 0.5 (tenant_lo starved). Report: `report_token_contention.md`. **[single-seed check pending]**

Jain caveat: `jain_service` is identical across schedulers for `noisy_neighbor` because both deliver every tenant's tokens eventually. That scenario is a latency story (report via SLO/TTFT); `token_contention` is where Jain earns its place.

Out of scope (future work): SGLang mirror (`pip install "sglang[all]"`, verify `ignore_eos` + priority field per B6, mirror the matrix), a VTC/fair-share scheduler (vLLM ships only FCFS and priority), per-team cost attribution.
