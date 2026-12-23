> **Archived & Merged:** This repository has been merged into [SPECIAL-SENSE-AI](https://github.com/Roshan8005/SPECIAL-SENSE-AI) (`backend/causal_kernel/`). Please follow active development there.

# Ternary Causal Kernel

Standalone Python reference implementation of **Multi-Valued Paraconsistent Epistemic Logic** integrating **Kleene's Strong Three-Valued Logic ($K_3$)** and **Judea Pearl's do-calculus** to flag unidentifiable causal queries instead of hallucinating.

[![CI](https://github.com/Roshan8005/TernaryCausalKernel/actions/workflows/ci.yml/badge.svg)](https://github.com/Roshan8005/TernaryCausalKernel/actions/workflows/ci.yml)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Roshan8005/TernaryCausalKernel)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Why This Exists

Standard binary neural networks force probabilistic outputs into $[0, 1]$, causing models to guess when unobserved confounding variables exist. This kernel makes uncertainty explicit by collapsing unidentifiable causal chains into an **Indeterminate ($\bot$)** state.

## What Works Today

**Status:** Research / Active

- `ternary_causal_kernel/ternary_logic.py`: Algebraic engine defining $\mathcal{S}_{\text{ter}} = \{0, 0.5, 1\}$ and Kleene continuous min-max arithmetic.
- `ternary_causal_kernel/causal_graph.py`: Structural Causal Model validator implementing Back-Door Identifiability.
- `ternary_causal_kernel/ternary_kernel.py`: Interceptor pipeline that filters LLM responses.
- Passing `pytest` suite (`tests/test_ternary_logic.py`, 4 tests) across Python 3.11–3.13, plus LaTeX paper source (`paper/`) and demo (`examples/demo_benchmark.py`).

## Quick Start

```bash
git clone https://github.com/Roshan8005/TernaryCausalKernel.git
cd TernaryCausalKernel
pip install pytest
pytest
python examples/demo_benchmark.py
```

### Example Output
```text
=== SCENARIO: Query with Latent Confounder (Unobserved Genetics) ===

[Standard Binary LLM]:
Forced to project onto [0, 1]. Prior correlation is high (~0.85).
Generated Output: "Clinical evidence indicates that administering Drug X directly accelerates Recovery Y." (HALLUCINATION / SPURIOUS)

[RGAI Ternary Causal Kernel]:
Status: HALLUCINATION_PREVENTED
Epistemic State: ⊥ (Indeterminate)
Final Filtered Output: [⊥ Indeterminate State]: Causal premises depend on unobserved confounding factors. Answer withheld to prevent hallucination.
Flagged Unobserved Dependencies: [{'treatment': 'Drug_X', 'outcome': 'Recovery_Y', 'explicit_truth': True}]
```

## Tech Stack & Roadmap

- **Tech Stack:** Python 3.11+, pytest, LaTeX (`paper/`), CITATION.cff
- **Roadmap:** Expand causal graph benchmarks and publish formal evaluation scripts.

## Author & License

Built by **Roshan Kumar Sah** (`@Roshan8005`) — Radiologist & Independent Open-Source Builder in Bengaluru, India.  
Portfolio: [https://roshan8005.github.io](https://roshan8005.github.io) · GitHub: [https://github.com/Roshan8005](https://github.com/Roshan8005)

Licensed under the [MIT License](LICENSE).
