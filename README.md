# Network of Thrones 🐉

**Authors:** Giacomo Venturini  
**Date:** May 2026  
**Course:** Network Analysis — MSc Data Science, University of Bologna

---

## Overview

Network analysis of the character interaction graph from George R.R. Martin's *A Song of Ice and Fire* (Book 1). Two characters are connected whenever their names appear within 15 words of each other in the text; edge weight encodes co-occurrence frequency.

The analysis covers:

- Global topology (degree distribution, edge density, small-world properties)
- Path structure (average path length, diameter, farthest vertices)
- Local clustering and transitivity
- Multi-dimensional centrality (degree, betweenness, closeness, eigenvector)
- Clique detection and cohesive substructure
- Community detection via Louvain, Greedy Modularity, and Girvan-Newman

### Centrality Visualizations

| Degree Centrality | Betweenness Centrality |
|---|---|
| ![Degree](images/cent_degree.png) | ![Betweenness](images/cent_betweenness.png) |

| Closeness Centrality | Eigenvector Centrality |
|---|---|
| ![Closeness](images/cent_closeness.png) | ![Eigenvector](images/cent_eigenvector.png) |

## Key findings

| Property | Value |
|---|---|
| Nodes | 187 |
| Edges | 684 |
| Edge density | 0.039 |
| Mean path length | 2.91 |
| Diameter | 7 |
| Global clustering | 0.33 |
| Max clique size | 10 |
| Louvain modularity | ~0.52 |

Top characters by all centrality measures: **Eddard Stark**, **Robert Baratheon**, **Catelyn Stark**.

## Dataset

Created by Andrew Beveridge — [`mathbeveridge/asoiaf`](https://github.com/mathbeveridge/asoiaf)  
License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0

## Repository structure

```
network-of-thrones/
├── network_of_thrones.py   # Full Python analysis (translation of original R)
├── requirements.txt        # Python dependencies
├── README.md
└── output/                 # Generated plots (created on first run)
```

## Setup & run

```bash
# 1. Clone the repo
git clone https://github.com/GiacomoVenturini1/Network_of_Thrones.git
cd Network_of_Thrones

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the analysis
python network_of_thrones.py
```

Output plots are saved in the working directory (or `output/` if you create it).

## Original R analysis

The original analysis was written in R Markdown using `igraph` and `sna`.  
The Python version replicates every section using `networkx`, `pandas`, `matplotlib`, and `python-louvain`.

---

*This project was completed as part of the Network Analysis course — MSc Data Science, Alma Mater Studiorum, University of Bologna.*
