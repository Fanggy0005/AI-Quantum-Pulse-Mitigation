# Pulse + AI for Error Mitigation (3-Qubit GHZ)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fanggy0005/AI-Quantum-Pulse-Mitigation/blob/main/Pulse%20%2B%20AI%20for%20Error%20Mitigation.ipynb)

This project explores **pulse-level quantum error mitigation / quantum optimal control** using **Reinforcement Learning (PPO)** on a noisy 3-qubit system targeting a **3-qubit GHZ state** (`(|000⟩ + |111⟩) / √2`). The RL agent's learned piecewise-constant X/Y control pulses are benchmarked against a white-box **L-BFGS-B** baseline computed with exact **JAX** gradients under the Lindblad master equation.

## Tech Stack
- Python 3.11+ (notebook executed on Google Colab Python `3.13` with an NVIDIA L4 GPU for JAX)
- **JAX** (`jax`, `jax.numpy`, `jax.scipy.linalg.expm` with `float64` / `complex128` precision)
- **Qiskit** (`qiskit.quantum_info.Operator`, `DensityMatrix`)
- **Gymnasium** (`gymnasium.Env`, `spaces.Box`)
- **Stable-Baselines3** (`PPO`; `SAC` also imported) — pulls in PyTorch
- **SciPy** (`scipy.optimize.minimize` with `L-BFGS-B`)
- **NumPy** & **Matplotlib**

## Pipeline Overview
1. **System Hamiltonian & Noise Model:** Defines a 3-qubit rotating-frame static ZZ coupling Hamiltonian (`H_static = 0.25 · 2π (ZZI + IZZ)`), 6 single-qubit X/Y drive controls (`2π` angular units), and 6 Lindblad collapse operators for amplitude damping (`T1`, `γ₁ = 0.015`) and pure dephasing (`T2`, `γ₂ = 0.020`).
2. **Vectorized Liouville-Space Propagator:** Precomputes the static + dissipative superoperator `S0` (`64×64`) and control superoperators `Sc` (`6×64×64`), then JIT-compiles an exact piecewise-constant step propagator (`fast_expm_step`) using `expm(S * dt)`.
3. **White-Box Baseline (L-BFGS-B):** Optimizes all `20 × 6 = 120` pulse amplitudes directly over `TOTAL_TIME = 1.5 ns` (`N_STEPS = 20`, `MAX_AMP = 1.0`) using exact JAX gradients (`maxiter=200`).
4. **RL Environment (`QuantumPulseEnvV2`):**
   - **Observation `(65,)`:** normalized time step + upper triangle of the `8×8` Hermitian density matrix (`36` real + `28` imaginary entries).
   - **Action `(6,)`:** continuous control amplitudes in `[-1, 1]` for `Q0_X, Q0_Y, Q1_X, Q1_Y, Q2_X, Q2_Y`.
   - **Reward:** delta-fidelity shaping (`10 × (F_t − F_{t-1})`), so undiscounted return (`γ = 1.0`) equals `10 × (F_final − F_init)`.
   - Replays the L-BFGS-B pulse sequence inside the environment to verify physics, trace preservation, and reward consistency.
5. **PPO Training & Evaluation:** Trains a Stable-Baselines3 `PPO("MlpPolicy")` agent (`pi=[256, 256]`, `vf=[256, 256]`, `lr=3e-4`, `n_steps=2048`, `batch_size=128`, `gamma=1.0`, `log_std_init=-1.0`, `300,000` timesteps, `device="cpu"`), saves `ppo_3qubit_pulse_v2.zip`, and plots fidelity evolution and learned control waveforms.

## Benchmarking Results (Executed Colab Run)
| Method | Initial Fidelity | Final Fidelity | Training Time | Notes |
| --- | ---: | ---: | ---: | --- |
| L-BFGS-B Baseline (JAX grads) | 0.5000 | **0.9614** | — | White-box upper bound (`maxiter=200`, `converged: False`) |
| PPO Agent (Stable-Baselines3) | 0.5000 | **0.9361** | ~1027 s (~17.1 min) | `301,056` steps at `~292 fps` (Colab L4 + CPU policy) |

## Setup & Usage

### Option A: Run in Google Colab (fastest for GPU-accelerated JAX)
Click the **Open in Colab** badge at the top of this README, select **Runtime → Change runtime type → GPU** (e.g., T4 or L4), and run all cells from top to bottom. Cell 1 installs `qiskit`, `gymnasium`, and `stable-baselines3` automatically.

### Option B: Run locally

#### 1. Clone this repository
```bash
git clone https://github.com/Fanggy0005/AI-Quantum-Pulse-Mitigation.git
cd AI-Quantum-Pulse-Mitigation
```

#### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> **Note:** On Windows, if `python` is not recognized, use `py -3.11 -m venv .venv`.

#### 3. Install dependencies
With `.venv` activated:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On Windows, standard `pip install jax` installs the **CPU** build of JAX (which works out of the box, though slower than Colab's L4 GPU). If PowerShell blocks `Activate.ps1`, run `.\.venv\Scripts\python.exe -m pip install --upgrade pip` and `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

#### 4. Run the notebook
**Option 1: VS Code (recommended)**
1. Open `Pulse + AI for Error Mitigation.ipynb` in VS Code (with the **Jupyter** extension installed).
2. Click **Select Kernel** → **Python Environments...** and choose your `.venv` environment.
3. **Skip Cell 1** (`!pip install ...`, since `requirements.txt` already installed everything) and run Cells 2–17 in order.

**Option 2: Jupyter in your browser**
```bash
pip install jupyter
jupyter notebook "Pulse + AI for Error Mitigation.ipynb"
```

> **Tip:**
> - **Cell 14 (`model.learn(total_timesteps=300_000)`) takes ~17 minutes on Colab L4** and can take longer on a local CPU. For a quick smoke test, temporarily lower `total_timesteps` (e.g., to `20_000`).
> - Cell 14 saves the trained policy to `ppo_3qubit_pulse_v2.zip` (excluded from Git via `.gitignore`).

### 5. Expected output (sanity check)
After running Cells 2–17 in order:
- **Cell 2:** `JAX Devices: [...]` and `Default float dtype: float64`
- **Cell 3:** `All libraries imported successfully.`
- **Cells 5–9:** `H_static shape: (8, 8)`, `Number of control ops: 6`, `Number of Lindblad noise ops: 6`, `Initial Fidelity (|000> -> GHZ): 0.5000`, `S0_jax shape: (64, 64) | Sc_jax shape: (6, 64, 64)`
- **Cell 10:** `Propagator test OK | Trace: 1.0`
- **Cell 11:** `L-BFGS-B Baseline Fidelity: ~0.9614`
- **Cell 13:** `Obs shape: (65,)`, `Env Fidelity == L-BFGS-B Fidelity (0.961395)`, `Density Trace: 1.000000`, `Total Reward: 4.613947 (expected: 4.613947)`
- **Cell 14:** `Training complete.` (saves `ppo_3qubit_pulse_v2.zip`)
- **Cell 15:** `Initial Fidelity: 0.5000`, `PPO Final Fidelity: ~0.9361`, `L-BFGS-B Baseline Fidelity: 0.9614`
- **Cells 16–17:** Fidelity evolution plot and 6-channel learned control pulse waveform plot

## Troubleshooting
- **`ModuleNotFoundError` for `jax`, `qiskit`, `gymnasium`, or `stable_baselines3`**
  Ensure your notebook kernel is set to `.venv` and run `pip install -r requirements.txt` inside that same environment (and skip Cell 1 locally).
- **PowerShell error: `Activate.ps1 cannot be loaded because running scripts is disabled`**
  Use Command Prompt (`.venv\Scripts\activate.bat`), or allow local scripts for the current session with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` before activating.
- **Wrong kernel / VS Code does not show `.venv`**
  Restart VS Code or reload the window after installing `requirements.txt` (which includes `ipykernel`), then select the `.venv` interpreter.
- **Slow training on local PC**
  CPU-only JAX runs the `64×64` matrix exponential slower than Colab's L4 GPU. Run the notebook in Google Colab (GPU runtime) for the full `300,000`-step training run, or reduce `total_timesteps` in Cell 14 for quick local experiments.
- **Optional `gym` warning in Cell 3 output**
  `Gym has been unmaintained since 2022...` comes from transitive detection by Stable-Baselines3/other packages and can be ignored — the notebook already uses `gymnasium`.
