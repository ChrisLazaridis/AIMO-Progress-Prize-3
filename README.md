# Pushing the Limits of General-Purpose LLMs on Mathematical Reasoning

**Public Score:** 14/50 | **Private Score:** TBD  
**Competition:** [AI Mathematical Olympiad - Progress Prize 3 (Kaggle)](https://kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3)

This repository contains the official code, benchmarking scripts, and academic write-up for my submission to the AIMO Progress Prize 3. 

The goal of this project was to test the upper bounds of inference-time compute using general-purpose, open-weight models (specifically the Qwen 3.5 35B-A3B MoE) without relying on domain-specific mathematical fine-tuning.

## 📂 Repository Structure

* `AIMO3_Writeup_Christos_Lazaridis.pdf` - The final academic paper detailing the architecture, ablation studies, and findings.
* `aimo3-submission.ipynb` - The primary inference pipeline tailored for the Kaggle evaluation server.
* `aimo3-benchmarking.ipynb` - The offline benchmarking setup used to test dynamic time allocation and hyperparameter optimizations against the AIME reference set.

## 🏗️ Architecture: Multi-Turn Tool-Integrated Reasoning (TIR)

Operating under strict offline constraints (1x NVIDIA H100 GPU, 5-hour limit for 50 problems), this solution implements a Python-driven orchestration loop:

1. **The Planner:** Frames problems as sequential computational steps, generating Python code to test hypotheses rather than attempting one-shot mathematical proofs.
2. **Self-Consistency & Execution:** Candidate scripts are validated against prohibited methods (e.g., probabilistic searches) and executed in isolated sandboxes with strict time limits.
3. **Ranking-Based Judge:** An evaluation layer that reviews reasoning paths and Python outputs to select the optimal computational branch.
4. **Dynamic Time Controller:** A custom budgeter that actively regulates the 18,000-second execution limit, recycling surplus time from easier problems to tackle harder ones.

## 🚀 Reproducibility & Usage

Because this pipeline relies on the mandatory `kaggle_evaluation.aimo_3_inference_server` API and an offline environment, the easiest way to reproduce these results is directly through Kaggle.

Both notebooks are fully public and modular. While the specific Kaggle dataset containing the model weights is private, researchers can seamlessly plug in their own model paths and adjust all core `vLLM` and pipeline hyperparameters.

**To configure your own run:**
Navigate to the third cell in either notebook to adjust the global configurations:
```python
# --- Global Pipeline Configurations ---
MODEL_PATH = "/path/to/your/model"
MAX_REASONING_STEPS = 5
TEMPERATURE_PLANNER = 0.6
TEMPERATURE_JUDGE = 0.3
CONTEXT_LIMIT = 32768