# Dijkstra's Shortest Path Optimization Lab

An interactive Streamlit application that demonstrates Dijkstra's shortest-path algorithm through a practical supply-chain logistics and distribution-network use case.

## Practical use case

A company operates suppliers, warehouses, regional hubs and retail/customer locations. Each directed link represents an available transportation connection. Its non-negative weight may represent distance, travel time, transportation cost, or another additive generalized cost. The application identifies a minimum-weight route between a chosen origin and destination.

## Features

- Three preloaded scenarios: regional distribution, urban parcel delivery and emergency relief.
- Editable directed or undirected weighted networks.
- Validation of missing values, blank node names, non-numeric weights and negative edge weights.
- Interactive network visualization with link weights and highlighted optimal route.
- Origin–destination shortest-path query and edge-by-edge route breakdown.
- Shortest distances and paths from the selected source to all reachable nodes.
- Algorithm execution trace showing node finalization and successful relaxations.
- Candidate alternative simple-path comparison.
- What-if link disruption analysis.
- Uniform transportation-cost sensitivity analysis.
- Network connectivity, density and degree analytics.
- CSV and JSON downloads.

## Algorithmic correctness

Dijkstra's algorithm requires **all edge weights to be non-negative**. Merely having no negative-weight cycle is not enough. The application rejects negative edge weights. If negative edges are required, use Bellman–Ford (which can also detect reachable negative cycles).

For a graph with `V` vertices and `E` edges, an adjacency-list implementation with a binary heap has time complexity `O((V + E) log V)` and graph storage complexity `O(V + E)`.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
streamlit run app.py
```

## How to use

1. Choose a starting scenario in the sidebar.
2. Select whether the network is directed or undirected.
3. Choose the meaning/unit of the edge weights.
4. Edit, add or delete links in the sidebar data editor. Every row describes a link with `From`, `To` and `Weight`.
5. Select the origin and destination.
6. Inspect the highlighted optimal route, total weight, leg-level breakdown and execution trace.
7. Explore all-source distances, alternative routes, link disruption and sensitivity analysis.
8. Export the network as JSON or the results as CSV.

## Data model

Each edge is represented by `(origin, destination, weight)`. A directed edge `A → B` does not imply that `B → A` exists. In an undirected network, a link is traversable in both directions.

Weights are numeric and non-negative. They should use one consistent additive unit for a given analysis. For example, use kilometres throughout, or minutes throughout; do not mix kilometres and rupees in the same run.

## Interpretation and limitations

- The algorithm optimizes the sum of edge weights, not multiple objectives simultaneously.
- The basic model does not impose vehicle capacity, time windows, traffic-dependent travel times, delivery priorities, vehicle routing constraints or service-level constraints.
- The uniform sensitivity slider scales every edge equally. It therefore scales the shortest-path cost without changing the route (for a positive multiplier).
- Alternative route enumeration uses NetworkX's `shortest_simple_paths`; it is a supplementary comparison feature and may be computationally expensive on large networks.
- The network layout is illustrative, not a geographic map. Node positions do not represent actual coordinates.
- A real deployment should use validated road, carrier, cost and service data.

## Suggested extensions

- Import network data from CSV or Excel.
- Use actual geographic coordinates and map-based routing.
- Add time-dependent travel costs and traffic scenarios.
- Add Bellman–Ford as a comparison when negative edge weights are meaningful.
- Add A* search when admissible geographic heuristics are available.
- Add multi-criteria routing, vehicle capacity and time-window constraints.
- Add scenario-based uncertainty and Monte Carlo travel-time analysis.

## Repository contents

```text
Dijkstra_Shortest_Path_Optimization_Lab/
├── app.py
├── requirements.txt
├── README.md
└── docs/
    └── Dijkstra_Application_Functionality_Guide.docx
```

## License and use

This is an educational and decision-support prototype. Review the license and validate all assumptions before using the software in operational or commercial settings.
