"""
Network of Thrones
Authors: Cristiano Saverio Scutari - Giacomo Venturini
Date: 2026-05-29

Python translation of the original R analysis.
Requires: networkx, pandas, numpy, matplotlib, python-louvain, scipy
Install:  pip install networkx pandas numpy matplotlib python-louvain scipy
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import community as community_louvain  # python-louvain
from itertools import combinations
from collections import Counter

# ── 0. Plot style ──────────────────────────────────────────────────────────────
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False,
                     "axes.spines.right": False})

# =============================================================================
# 1. LOAD DATA
# =============================================================================
NODES_URL = ("https://raw.githubusercontent.com/mathbeveridge/asoiaf/"
             "refs/heads/master/data/asoiaf-book1-nodes.csv")
EDGES_URL  = ("https://raw.githubusercontent.com/mathbeveridge/asoiaf/"
              "refs/heads/master/data/asoiaf-book1-edges.csv")

nodes = pd.read_csv(NODES_URL)
edges = pd.read_csv(EDGES_URL)

# Build undirected weighted graph
G = nx.Graph()
for _, row in nodes.iterrows():
    G.add_node(row["Id"], label=row["Label"])
for _, row in edges.iterrows():
    G.add_edge(row["Source"], row["Target"], weight=row["weight"])

# Inverse weight (used as distance by path/community algorithms)
for u, v, d in G.edges(data=True):
    d["inv_weight"] = 1.0 / d["weight"]

print("Nodes      :", G.number_of_nodes())   # 187
print("Edges      :", G.number_of_edges())   # 684
print("Directed   :", G.is_directed())
print("Connected  :", nx.is_connected(G))
print("Edge density:", round(nx.density(G), 6))

# =============================================================================
# 2. ALTERNATIVE REPRESENTATIONS
# =============================================================================
print("\nFirst 6 edges:")
print(edges[["Source", "Target", "weight"]].head(6))

adj = nx.to_numpy_array(G)
print("Zero entries in adjacency matrix:", int((adj == 0).sum()))

# =============================================================================
# 3. GLOBAL PROPERTIES
# =============================================================================
degrees    = dict(G.degree())
deg_values = list(degrees.values())
strengths  = {n: sum(d["weight"] for _, _, d in G.edges(n, data=True))
              for n in G.nodes()}
str_values = list(strengths.values())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].hist(deg_values, bins=20, color="lightblue", edgecolor="white", range=(0, 50))
axes[0].set_xlabel("Vertex Degree")
axes[0].set_ylabel("Frequency")
axes[0].set_title("Degree Distribution")

axes[1].hist(str_values, bins=15, color="pink", edgecolor="white")
axes[1].set_xlabel("Vertex Strength")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Strength Distribution")

deg_dist = nx.degree_histogram(G)
nonzero  = [(d, p) for d, p in enumerate(deg_dist) if p > 0]
dd_x, dd_y = zip(*nonzero)
axes[2].loglog(dd_x, dd_y, "o", color="blue", markersize=4)
axes[2].set_xlabel("Degree (log scale)")
axes[2].set_ylabel("Frequency (log scale)")
axes[2].set_title("Degree Distribution (log-log)")

plt.tight_layout()
plt.savefig("degree_distributions.png", bbox_inches="tight")
plt.show()
print("→ saved degree_distributions.png")

# Degree vs Average Neighbour Degree
avg_neigh = nx.average_neighbor_degree(G)
x_deg  = [degrees[n] for n in G.nodes()]
y_neigh = [avg_neigh[n] for n in G.nodes()]

plt.figure(figsize=(6, 5))
plt.loglog(x_deg, y_neigh, "o", color="goldenrod", markersize=4, alpha=0.7)
plt.xlabel("Vertex Degree (log scale)")
plt.ylabel("Average Neighbor Degree (log scale)")
plt.title("Degree vs Neighbor Degree")
plt.tight_layout()
plt.savefig("degree_vs_neighbor.png", bbox_inches="tight")
plt.show()
print("→ saved degree_vs_neighbor.png")

print("\nWeak assortative mixing (no strong trend visible)")

# =============================================================================
# 4. PATH STRUCTURE
# =============================================================================
avg_path = nx.average_shortest_path_length(G)
diameter = nx.diameter(G)
print(f"\nMean distance (unweighted): {avg_path:.6f}")
print(f"Diameter    (unweighted): {diameter}")

# Farthest vertices (weighted = inverse weight as distance)
all_pairs = dict(nx.all_pairs_dijkstra_path_length(G, weight="inv_weight"))
max_dist, fv1, fv2 = 0, None, None
for u in all_pairs:
    for v, d in all_pairs[u].items():
        if d > max_dist:
            max_dist, fv1, fv2 = d, u, v

sp_w = nx.dijkstra_path(G, fv1, fv2, weight="inv_weight")
print(f"\nFarthest vertices (weighted): {fv1} → {fv2}")
print("Path:", " → ".join(sp_w))

# Unweighted farthest
eccentricity = nx.eccentricity(G)
fv_u1, fv_u2 = None, None
for u in G.nodes():
    if eccentricity[u] == diameter:
        fv_u1 = u
        break
sp_uw = nx.shortest_path(G, fv_u1, weight=None)
fv_u2 = max(sp_uw, key=lambda v: len(sp_uw[v]))
uw_path = sp_uw[fv_u2]
print(f"\nFarthest vertices (unweighted): {fv_u1} → {fv_u2}")
print("Path:", " → ".join(uw_path))

def plot_subpath(G, path, title):
    sub = G.subgraph(path)
    pos = nx.spring_layout(sub, seed=42)
    plt.figure(figsize=(6, 4))
    nx.draw(sub, pos, with_labels=True, node_color="gold",
            node_size=600, font_size=7, edge_color="gray")
    plt.title(title)
    fname = title.lower().replace(" ", "_") + ".png"
    plt.savefig(fname, bbox_inches="tight")
    plt.show()
    print(f"→ saved {fname}")

plot_subpath(G, sp_w,  "Weighted Shortest Path (farthest)")
plot_subpath(G, uw_path, "Unweighted Shortest Path (farthest)")

# =============================================================================
# 5. LOCAL PATTERNS (TRANSITIVITY / CLUSTERING)
# =============================================================================
global_cc = nx.transitivity(G)
local_cc  = nx.clustering(G)
print(f"\nGlobal clustering coefficient (transitivity): {global_cc:.7f}")

x_deg2 = [degrees[n] for n in G.nodes()]
y_lcc  = [local_cc[n] for n in G.nodes()]

plt.figure(figsize=(6, 5))
plt.scatter(x_deg2, y_lcc, color="magenta", alpha=0.5, s=20)
plt.xlabel("Vertex Degree")
plt.ylabel("Local Clustering Coefficient")
plt.title("Degree vs Local Clustering Coefficient")
plt.tight_layout()
plt.savefig("clustering_vs_degree.png", bbox_inches="tight")
plt.show()
print("→ saved clustering_vs_degree.png")

# =============================================================================
# 6. CENTRALITY
# =============================================================================
deg_c = nx.degree_centrality(G)
btw   = nx.betweenness_centrality(G, weight="inv_weight", normalized=True)
clo   = nx.closeness_centrality(G, distance="inv_weight")
eig   = nx.eigenvector_centrality(G, max_iter=1000)

centrality = pd.DataFrame({
    "name"        : list(G.nodes()),
    "degree"      : [degrees[n]  for n in G.nodes()],
    "betweenness" : [btw[n]      for n in G.nodes()],
    "closeness"   : [clo[n]      for n in G.nodes()],
    "eigenvector" : [eig[n]      for n in G.nodes()],
})

top_n = 7
measures = ["degree", "betweenness", "closeness", "eigenvector"]

for m in measures:
    print(f"\nTop {top_n} by {m}:")
    print(centrality[["name", m]].sort_values(m, ascending=False)
          .head(top_n).to_string(index=False))

# Characters in top-7 for ALL measures
ranks = centrality[measures].rank(ascending=False)
in_top = (ranks <= top_n).all(axis=1)
print("\nIn top-7 for ALL centrality measures:")
print(centrality.loc[in_top, "name"].tolist())

# =============================================================================
# 7. CLIQUE ANALYSIS
# =============================================================================
cliques     = list(nx.find_cliques(G))
clique_num  = max(len(c) for c in cliques)
print(f"\nClique number (max clique size): {clique_num}")

size_dist = Counter(len(c) for c in cliques)
print("Clique size distribution:", dict(sorted(size_dist.items())))

largest = [c for c in cliques if len(c) == clique_num]
print(f"Number of maximum cliques: {len(largest)}")

node_freq = Counter(n for c in largest for n in c)
clique_df = (pd.DataFrame(node_freq.items(), columns=["name", "clique_freq"])
             .sort_values("clique_freq", ascending=False)
             .merge(centrality, on="name"))
print("\nClique membership × centrality:")
print(clique_df.to_string(index=False))

# =============================================================================
# 8. COMMUNITY DETECTION
# =============================================================================

# --- Louvain (python-louvain uses modularity maximisation) ---
partition_louvain = community_louvain.best_partition(G, weight="weight")
mod_louvain = community_louvain.modularity(partition_louvain, G, weight="weight")
print(f"\nLouvain modularity: {mod_louvain:.5f}")
print("Louvain community sizes:",
      dict(Counter(partition_louvain.values())))

# --- Girvan-Newman (edge betweenness, analogous to cluster_edge_betweenness) ---
from networkx.algorithms.community import girvan_newman
gn_gen = girvan_newman(G)
# advance until we get roughly 15 communities (matching R output)
gn_communities = None
for comms in gn_gen:
    if len(comms) >= 15:
        gn_communities = comms
        break
gn_part = {}
for i, comm in enumerate(gn_communities):
    for node in comm:
        gn_part[node] = i
mod_gn = nx.algorithms.community.quality.modularity(
    G, gn_communities, weight="weight")
print(f"\nGirvan-Newman modularity (~15 comms): {mod_gn:.5f}")

# --- Greedy modularity (analogous to cluster_fast_greedy) ---
from networkx.algorithms.community import greedy_modularity_communities
fg_communities = list(greedy_modularity_communities(G, weight="weight"))
fg_part = {}
for i, comm in enumerate(fg_communities):
    for node in comm:
        fg_part[node] = i
mod_fg = nx.algorithms.community.quality.modularity(
    G, fg_communities, weight="weight")
print(f"\nGreedy modularity: {mod_fg:.5f}")
print("Greedy community sizes:", dict(Counter(fg_part.values())))

# =============================================================================
# 9. NETWORK VISUALISATIONS (community-coloured)
# =============================================================================
def get_colors(partition):
    """Map integer community IDs to hex colours."""
    n_comm = len(set(partition.values()))
    cmap   = plt.colormaps.get_cmap("tab20").resampled(n_comm)
    return {node: mcolors.to_hex(cmap(cid))
            for node, cid in partition.items()}

def draw_network(G, partition, layout, title, degrees, filename):
    colors   = get_colors(partition)
    node_cols = [colors[n] for n in G.nodes()]

    deg_vals  = np.array([degrees[n] for n in G.nodes()], dtype=float)
    node_size = np.sqrt(deg_vals + 1) * 30

    w_vals  = np.array([d["weight"] for _, _, d in G.edges(data=True)], dtype=float)
    e_width = np.sqrt(w_vals) / 5

    top10pct = np.quantile(deg_vals, 0.90)
    labels   = {n: n for n in G.nodes() if degrees[n] >= top10pct}

    plt.figure(figsize=(14, 14))
    nx.draw_networkx_nodes(G, layout, node_color=node_cols,
                           node_size=node_size, alpha=0.85)
    nx.draw_networkx_edges(G, layout, width=e_width,
                           edge_color="gray", alpha=0.3)
    nx.draw_networkx_labels(G, layout, labels=labels,
                            font_size=6, font_color="black")
    plt.title(title, fontsize=14)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight", dpi=120)
    plt.show()
    print(f"→ saved {filename}")

np.random.seed(7)
pos_kk = nx.kamada_kawai_layout(G, weight="inv_weight")
pos_fr = nx.spring_layout(G, seed=7, weight="weight")

layouts = {"Kamada-Kawai": pos_kk, "Fruchterman-Reingold": pos_fr}
methods = {
    "Fast Greedy"     : fg_part,
    "Edge Betweenness": gn_part,
    "Louvain"         : partition_louvain,
}

for l_name, pos in layouts.items():
    for m_name, part in methods.items():
        fname = f"{m_name.replace(' ','_')}_{l_name.replace('-','_')}.png"
        draw_network(G, part, pos, f"{m_name} – {l_name}",
                     degrees, fname)

# =============================================================================
# 10. CENTRALITY TARGET PLOTS
# =============================================================================
def centrality_scatter(G, layout, centrality_vals, title, partition, filename):
    colors    = get_colors(partition)
    node_cols = [colors[n] for n in G.nodes()]
    c_arr     = np.array([centrality_vals[n] for n in G.nodes()])
    top10     = np.quantile(c_arr, 0.90)
    labels    = {n: n for n in G.nodes() if centrality_vals[n] >= top10}

    plt.figure(figsize=(12, 12))
    nx.draw_networkx_nodes(G, layout, node_color=node_cols,
                           node_size=c_arr / c_arr.max() * 500 + 50, alpha=0.85)
    nx.draw_networkx_edges(G, layout, edge_color="lightgray", alpha=0.4, width=0.5)
    nx.draw_networkx_labels(G, layout, labels=labels, font_size=6)
    plt.title(title, fontsize=13)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, bbox_inches="tight", dpi=120)
    plt.show()
    print(f"→ saved {filename}")

cent_plots = [
    (degrees,       "Degree Centrality – Louvain",       "cent_degree.png"),
    (btw,           "Betweenness Centrality – Louvain",  "cent_betweenness.png"),
    (clo,           "Closeness Centrality – Louvain",    "cent_closeness.png"),
    (eig,           "Eigenvector Centrality – Louvain",  "cent_eigenvector.png"),
]
for vals, title, fname in cent_plots:
    centrality_scatter(G, pos_kk, vals, title, partition_louvain, fname)

# =============================================================================
# 11. CONCLUSIONS  (printed summary)
# =============================================================================
print("""
=== Conclusions ===
The character interaction network of A Song of Ice and Fire deviates from a
random structure, consistent with narrative connections.

1. Hub-dominated: most characters have few connections; a small number dominate
   all centrality measures (Eddard Stark, Robert Baratheon, Catelyn Stark).

2. Small-world: average path length ≈ 2.9 and diameter = 7 indicate efficient
   reachability across the network.

3. Community structure: all three methods reveal distinct social spheres
   (Northern storyline, King's Landing court, Daenerys arc, Night's Watch).
   Louvain / Fast Greedy agree closely (mod ≈ 0.51); Girvan-Newman fragments
   further, reflecting its hierarchical edge-removal approach.

4. Cohesive core: multiple maximum cliques of size 10 overlap around King's
   Landing, with hub characters acting as bridges between communities.
""")
