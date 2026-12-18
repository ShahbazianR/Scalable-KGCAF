# KGCAF: Knowledge-Guided Collaborative Attention Framework

Official implementation of the **Knowledge-Guided Collaborative Attention Framework (KGCAF)**, a scalable hybrid architecture designed to solve large-scale Multi-Depot Vehicle Routing Problems with Time Windows (MDVRPTW).



## 1. Overview
KGCAF addresses the computational and logical challenges of large-scale logistics by combining deep learning with structural optimization. The framework uses a profile-based decomposition strategy to allow multiple depots to coordinate and optimize routes in parallel while strictly adhering to operational constraints.

### Core Contributions
* **Knowledge-Guided Feasibility:** Embeds logical constraints directly into the neural network using node masking, ensuring valid routes without requiring heavy penalty functions.
* **Profile-Based Decomposition:** Breaks down global multi-depot complexity into localized, manageable tasks for superior scalability.
* **Hybrid Optimization Loop:** Unifies the rapid decision-making of Graph Attention Networks (GAT) with the precision of adaptive heuristic search.
* **Parallel Execution:** Supports asynchronous optimization across multiple depots to achieve real-time performance in industrial scenarios.



---

## 2. Project Structure

This repository is organized into core utility modules and dataset-specific execution scripts:

| File Name | Description |
| :--- | :--- |
| **`Utils.py`** | Contains the `VRPInstance` class, distance matrix calculations, and sequence parsers. |
| **`Heuristics.py`** | Implements the adaptive large neighborhood search and local search operators. |
| **`main_Cordeau.py`** | Standard execution script for Cordeau benchmark instances. |
| **`main_Vidal.py`** | Standard execution script for Vidal benchmark instances. |
| **`main_DH_...`** | Scripts implementing the **Decomposition-Heuristic** (DH) variants. |
| **`main_...-Threading.py`**| Versions optimized for high-speed multi-threaded parallel execution. |

---

## 2. Citation

[Read the published article](https://doi.org/10.1016/j.cie.2026.112282) in *Computers & Industrial Engineering*.

```bibtex
@article{KGCAF2026,
  author = {Movahedkor, Narges and Shahbazian, Reza and Guerriero, Francesca},
  title = {Scalable knowledge-guided framework for large multi-depot vehicle routing},
  journal = {Computers \& Industrial Engineering},
  volume = {220},
  pages = {112282},
  year = {2026},
  doi = {10.1016/j.cie.2026.112282},
  url = {https://doi.org/10.1016/j.cie.2026.112282}
}
```
