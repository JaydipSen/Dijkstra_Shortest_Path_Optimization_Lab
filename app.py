import streamlit as st
import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import heapq
import math
import json
import io
from collections import defaultdict

st.set_page_config(page_title="Dijkstra's Shortest Path Optimization Lab",
                   page_icon="🧭", layout="wide")

st.title("🧭 Dijkstra's Shortest Path Optimization Lab")
st.caption("A supply-chain logistics decision-support and algorithm learning environment")

st.markdown("""
This laboratory models a distribution network of suppliers, warehouses, distribution
centres and retail outlets. It finds a minimum-cost route between a selected origin and
destination using Dijkstra's algorithm.
""")

# ---------------------------- Scenario data ----------------------------
SCENARIOS = {
    "Regional distribution network": [
        ("Supplier A", "Central Warehouse", 8),
        ("Supplier A", "North Hub", 13),
        ("Supplier B", "Central Warehouse", 6),
        ("Supplier B", "East Hub", 9),
        ("Central Warehouse", "North Hub", 4),
        ("Central Warehouse", "South Hub", 7),
        ("Central Warehouse", "East Hub", 5),
        ("North Hub", "Retail North", 6),
        ("North Hub", "East Hub", 3),
        ("East Hub", "Retail East", 4),
        ("East Hub", "South Hub", 2),
        ("South Hub", "Retail South", 5),
        ("South Hub", "Retail East", 8),
        ("Retail North", "Retail East", 7),
        ("Supplier B", "South Hub", 16),
    ],
    "Urban parcel delivery network": [
        ("Depot", "Zone A", 4), ("Depot", "Zone B", 7), ("Depot", "Zone C", 9),
        ("Zone A", "Zone D", 5), ("Zone A", "Zone B", 2), ("Zone B", "Zone D", 3),
        ("Zone B", "Zone E", 6), ("Zone C", "Zone E", 2), ("Zone C", "Zone F", 8),
        ("Zone D", "Zone G", 4), ("Zone E", "Zone G", 2), ("Zone E", "Zone F", 3),
        ("Zone F", "Customer F", 4), ("Zone G", "Customer G", 3),
        ("Zone G", "Customer F", 6),
    ],
    "Emergency relief distribution": [
        ("Relief Base", "Town A", 5), ("Relief Base", "Town B", 8),
        ("Town A", "Town C", 4), ("Town A", "Town B", 2),
        ("Town B", "Town C", 1), ("Town B", "Town D", 7),
        ("Town C", "Town D", 3), ("Town C", "Town E", 6),
        ("Town D", "Town F", 2), ("Town E", "Town F", 2),
        ("Town E", "Town G", 5), ("Town F", "Town G", 1),
    ],
}

def build_graph(edges, directed=True):
    G = nx.DiGraph() if directed else nx.Graph()
    for u, v, w in edges:
        G.add_edge(str(u).strip(), str(v).strip(), weight=float(w))
    return G

def dijkstra_trace(G, source):
    """Dijkstra with a trace of settled nodes and successful relaxations."""
    dist = {n: math.inf for n in G.nodes}
    pred = {n: None for n in G.nodes}
    dist[source] = 0.0
    pq = [(0.0, source)]
    settled, trace = set(), []
    relaxations = 0
    while pq:
        d, u = heapq.heappop(pq)
        if u in settled:
            continue
        settled.add(u)
        trace.append({"step": len(trace)+1, "event": "Settle node",
                      "node": u, "distance": d,
                      "detail": f"Finalized {u} at distance {d:g}"})
        for v, data in G[u].items():
            w = float(data["weight"])
            candidate = d + w
            if candidate < dist[v]:
                old = dist[v]
                dist[v] = candidate
                pred[v] = u
                relaxations += 1
                heapq.heappush(pq, (candidate, v))
                trace.append({"step": len(trace)+1, "event": "Relax edge",
                              "node": v, "distance": candidate,
                              "detail": f"{u} → {v}: {old if math.isfinite(old) else '∞'} → {candidate:g}"})
    return dist, pred, trace, len(settled), relaxations

def reconstruct_path(pred, source, target):
    if source == target:
        return [source]
    if pred.get(target) is None:
        return []
    path, cur = [], target
    while cur is not None:
        path.append(cur)
        if cur == source:
            return list(reversed(path))
        cur = pred.get(cur)
    return []

def path_edges(G, path):
    rows = []
    for i, (u, v) in enumerate(zip(path[:-1], path[1:]), 1):
        rows.append({"Leg": i, "From": u, "To": v,
                     "Cost": float(G[u][v]["weight"])})
    return rows

def graph_figure(G, path=None, source=None, target=None, title="Distribution network"):
    pos = nx.spring_layout(G, seed=17, k=1.15)
    edge_x, edge_y, edge_text = [], [], []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]; edge_y += [y0, y1, None]
        edge_text.append(f"{u} → {v}: {data['weight']:g}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                             line=dict(width=1.5, color="#9AA4B2"),
                             hoverinfo="none", name="Network links"))
    # edge labels
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]; x1, y1 = pos[v]
        fig.add_annotation(x=(x0+x1)/2, y=(y0+y1)/2,
                           text=f"{data['weight']:g}", showarrow=False,
                           font=dict(size=10, color="#475569"),
                           bgcolor="rgba(255,255,255,0.75)")
    route_edges = set(zip(path[:-1], path[1:])) if path else set()
    if not G.is_directed() and path:
        route_edges |= {(v, u) for u, v in route_edges}
    rx, ry = [], []
    for u, v in route_edges:
        x0, y0 = pos[u]; x1, y1 = pos[v]
        rx += [x0, x1, None]; ry += [y0, y1, None]
    if rx:
        fig.add_trace(go.Scatter(x=rx, y=ry, mode="lines",
                                 line=dict(width=5, color="#16A34A"),
                                 hoverinfo="none", name="Optimal route"))
    colors = []
    for n in G.nodes:
        if n == source: colors.append("#2563EB")
        elif n == target: colors.append("#DC2626")
        elif path and n in path: colors.append("#16A34A")
        else: colors.append("#F59E0B")
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in G.nodes], y=[pos[n][1] for n in G.nodes],
        mode="markers+text", text=list(G.nodes), textposition="top center",
        marker=dict(size=25, color=colors, line=dict(width=1.5, color="white")),
        customdata=[[n] for n in G.nodes],
        hovertemplate="<b>%{customdata[0]}</b><extra></extra>",
        name="Locations"))
    fig.update_layout(title=title, showlegend=True, height=570,
                      margin=dict(l=10,r=10,t=50,b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      plot_bgcolor="white")
    return fig

# ---------------------------- Sidebar ----------------------------
st.sidebar.header("⚙️ Network configuration")
scenario = st.sidebar.selectbox("Starting scenario", list(SCENARIOS.keys()))
directed = st.sidebar.toggle("Directed network", value=True,
                             help="Directed links represent one-way routes. Turn off for two-way links.")
weight_unit = st.sidebar.selectbox("Edge-weight interpretation",
                                   ["Cost units", "Distance (km)", "Travel time (hours)", "Travel time (minutes)"])
st.sidebar.caption("All edge weights must be non-negative.")

default_edges = SCENARIOS[scenario]
if "edge_df" not in st.session_state or st.session_state.get("loaded_scenario") != scenario:
    st.session_state.edge_df = pd.DataFrame(default_edges, columns=["From", "To", "Weight"])
    st.session_state.loaded_scenario = scenario

st.sidebar.subheader("Edit network links")
edited = st.sidebar.data_editor(
    st.session_state.edge_df, num_rows="dynamic", use_container_width=True,
    column_config={"From": st.column_config.TextColumn("From", required=True),
                   "To": st.column_config.TextColumn("To", required=True),
                   "Weight": st.column_config.NumberColumn("Weight", min_value=0.0, step=1.0, required=True)}
)
st.session_state.edge_df = edited

col_a, col_b = st.sidebar.columns(2)
with col_a:
    if st.button("Reset scenario", use_container_width=True):
        st.session_state.edge_df = pd.DataFrame(default_edges, columns=["From", "To", "Weight"])
        st.rerun()
with col_b:
    if st.button("Clear links", use_container_width=True):
        st.session_state.edge_df = pd.DataFrame(columns=["From", "To", "Weight"])
        st.rerun()

# ---------------------------- Validation ----------------------------
df = st.session_state.edge_df.copy()
errors = []
if df.empty:
    errors.append("Add at least one network link.")
else:
    if df[["From", "To", "Weight"]].isna().any().any():
        errors.append("Every row must have From, To and Weight values.")
    if not errors:
        df["From"] = df["From"].astype(str).str.strip()
        df["To"] = df["To"].astype(str).str.strip()
        if (df["From"] == "").any() or (df["To"] == "").any():
            errors.append("Location names cannot be blank.")
        if (pd.to_numeric(df["Weight"], errors="coerce").isna()).any():
            errors.append("Weights must be numeric.")
        elif (pd.to_numeric(df["Weight"]) < 0).any():
            errors.append("Negative edge weights are not permitted by Dijkstra's algorithm.")
        if (df["From"] == df["To"]).any():
            st.warning("Self-loops are present. They are allowed but cannot improve a path when weights are non-negative.")

if errors:
    for e in errors: st.error(e)
    st.stop()

df["Weight"] = pd.to_numeric(df["Weight"]).astype(float)
G = build_graph(df[["From","To","Weight"]].itertuples(index=False, name=None), directed)
if G.number_of_nodes() == 0:
    st.warning("The network is empty.")
    st.stop()

# ---------------------------- Overview ----------------------------
nodes = sorted(G.nodes)
st.subheader("1. Network overview")
m1,m2,m3,m4 = st.columns(4)
m1.metric("Locations (nodes)", G.number_of_nodes())
m2.metric("Links (edges)", G.number_of_edges())
m3.metric("Network type", "Directed" if directed else "Undirected")
m4.metric("Average link weight", f"{df.Weight.mean():.2f} {weight_unit.lower()}")
st.plotly_chart(graph_figure(G, title="Current logistics network"), use_container_width=True)

# ---------------------------- Query ----------------------------
st.subheader("2. Shortest-path query")
c1,c2,c3 = st.columns([1,1,1])
source = c1.selectbox("Origin", nodes, index=0)
target = c2.selectbox("Destination", nodes, index=min( min(1,len(nodes)-1), len(nodes)-1))
stop_at_target = c3.toggle("Stop when destination is finalized", value=True,
                           help="The displayed trace can stop once the destination is settled.")
dist, pred, trace, settled_count, relax_count = dijkstra_trace(G, source)
path = reconstruct_path(pred, source, target)
if stop_at_target and target in path:
    # Retain trace through the settle event for the destination.
    cut = next((i for i,x in enumerate(trace) if x["event"]=="Settle node" and x["node"]==target), len(trace)-1)
    shown_trace = trace[:cut+1]
else:
    shown_trace = trace

reachable = math.isfinite(dist.get(target, math.inf))
if reachable:
    st.success(f"Minimum {weight_unit.lower()} from **{source}** to **{target}**: **{dist[target]:g}**")
    st.markdown("**Optimal route:** " + " → ".join(path))
else:
    st.error(f"No route exists from **{source}** to **{target}** in the current network.")

left, right = st.columns([1.25,1])
with left:
    st.plotly_chart(graph_figure(G, path if reachable else None, source, target,
                                 "Optimal route highlighted in green"), use_container_width=True)
with right:
    st.markdown("#### Route summary")
    st.metric("Minimum total", f"{dist[target]:g}" if reachable else "Unreachable",
              help=f"Unit: {weight_unit}")
    st.metric("Number of links", max(0,len(path)-1) if reachable else "—")
    st.metric("Intermediate stops", max(0,len(path)-2) if reachable else "—")
    st.metric("Nodes finalized", settled_count)
    st.metric("Successful relaxations", relax_count)
    if reachable and len(path)>1:
        route_df = pd.DataFrame(path_edges(G,path))
        st.dataframe(route_df, use_container_width=True, hide_index=True)
        st.metric("Average cost per leg", f"{route_df.Cost.mean():.2f}")

# ---------------------------- All destinations ----------------------------
st.subheader("3. Shortest distances from the selected origin")
all_rows = []
for n in nodes:
    p = reconstruct_path(pred, source, n)
    all_rows.append({"Destination": n,
                     "Minimum weight": dist[n] if math.isfinite(dist[n]) else None,
                     "Reachable": math.isfinite(dist[n]),
                     "Number of links": len(p)-1 if p else None,
                     "Path": " → ".join(p) if p else "No route"})
all_df = pd.DataFrame(all_rows).sort_values("Minimum weight", na_position="last")
st.dataframe(all_df, use_container_width=True, hide_index=True)
finite_df = all_df.dropna(subset=["Minimum weight"])
if not finite_df.empty:
    bar = px.bar(finite_df, x="Destination", y="Minimum weight",
                 color="Minimum weight", title=f"Minimum route weight from {source}",
                 color_continuous_scale="Blues")
    st.plotly_chart(bar, use_container_width=True)

# ---------------------------- Algorithm trace ----------------------------
st.subheader("4. Algorithm execution trace")
st.markdown("The trace records node finalization and successful edge relaxations. "
            "A node is finalized when it is removed from the priority queue with its current minimum tentative distance.")
trace_df = pd.DataFrame(shown_trace)
if not trace_df.empty:
    st.dataframe(trace_df[["step","event","node","distance","detail"]],
                 use_container_width=True, hide_index=True)
    st.download_button("Download execution trace (CSV)",
                       trace_df.to_csv(index=False).encode("utf-8"),
                       "dijkstra_execution_trace.csv", "text/csv")
else:
    st.info("No trace is available.")

# ---------------------------- Alternative route comparison ----------------------------
st.subheader("5. Alternative-route comparison")
st.caption("The shortest simple paths are enumerated for comparison. This is a comparison feature, not part of Dijkstra's core algorithm.")
max_paths = st.slider("Maximum alternative paths to display", 1, 10, 5)
alternatives = []
if reachable:
    try:
        gen = nx.shortest_simple_paths(G, source, target, weight="weight")
        for p in gen:
            cost = sum(G[u][v]["weight"] for u,v in zip(p[:-1],p[1:]))
            alternatives.append({"Rank":len(alternatives)+1, "Route":" → ".join(p),
                                 "Total weight":cost, "Links":len(p)-1})
            if len(alternatives) >= max_paths: break
    except (nx.NetworkXNoPath, nx.NodeNotFound, nx.NetworkXError):
        pass
if alternatives:
    alt_df = pd.DataFrame(alternatives)
    st.dataframe(alt_df, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(alt_df, x="Rank", y="Total weight",
                           hover_data=["Route"], title="Cost of candidate routes"),
                    use_container_width=True)
else:
    st.info("No alternative route is available for this origin–destination pair.")

# ---------------------------- Disruption analysis ----------------------------
st.subheader("6. What-if disruption analysis")
st.markdown("Temporarily remove a link to simulate a road closure, failed transport corridor, or unavailable carrier connection.")
edge_options = [f"{u} → {v} (weight {d['weight']:g})" for u,v,d in G.edges(data=True)]
if edge_options:
    selected_edge_label = st.selectbox("Link to disrupt", edge_options)
    idx = edge_options.index(selected_edge_label)
    u0,v0,_ = list(G.edges(data=True))[idx]
    G2 = G.copy()
    G2.remove_edge(u0,v0)
    d2,p2,_,_,_ = dijkstra_trace(G2, source)
    pth2 = reconstruct_path(p2, source, target)
    a,b = st.columns(2)
    with a:
        st.markdown("**Original network**")
        st.metric("Shortest weight", f"{dist[target]:g}" if reachable else "Unreachable")
        st.caption(" → ".join(path) if reachable else "No route")
    with b:
        st.markdown("**After link disruption**")
        if math.isfinite(d2.get(target, math.inf)):
            st.metric("New shortest weight", f"{d2[target]:g}",
                      delta=(d2[target]-dist[target]) if reachable else None,
                      delta_color="inverse")
            st.caption(" → ".join(pth2))
        else:
            st.metric("New shortest weight", "Unreachable")
            st.caption("The disruption disconnects the destination from the origin.")
    st.plotly_chart(graph_figure(G2, pth2 if pth2 else None, source, target,
                                 f"Network after disruption: {u0} → {v0} removed"),
                    use_container_width=True)

# ---------------------------- Sensitivity ----------------------------
st.subheader("7. Transportation-cost sensitivity analysis")
st.markdown("Apply a uniform percentage change to every link weight to examine how the total route cost responds. "
            "With a uniform positive multiplier, the selected shortest route does not change; only its total cost scales.")
pct = st.slider("Uniform link-cost change (%)", -50, 200, 20, 5)
factor = 1 + pct/100
sensitive_cost = dist[target]*factor if reachable else None
s1,s2 = st.columns(2)
s1.metric("Original shortest-path weight", f"{dist[target]:g}" if reachable else "Unreachable")
s2.metric("Adjusted shortest-path weight", f"{sensitive_cost:g}" if reachable else "Unreachable",
          delta=f"{pct:+d}%")
if reachable:
    sens = pd.DataFrame({"Cost change (%)":[-50,-25,0,25,50,100,150,200]})
    sens["Shortest-path total"] = sens["Cost change (%)"].apply(lambda x: dist[target]*(1+x/100))
    st.plotly_chart(px.line(sens, x="Cost change (%)", y="Shortest-path total",
                            markers=True, title="Uniform cost sensitivity"),
                    use_container_width=True)

# ---------------------------- Network analytics ----------------------------
st.subheader("8. Network structure and analytics")
deg = pd.DataFrame({"Location":nodes,
                    "In-degree":[G.in_degree(n) if G.is_directed() else G.degree(n) for n in nodes],
                    "Out-degree":[G.out_degree(n) if G.is_directed() else G.degree(n) for n in nodes]})
st.dataframe(deg, use_container_width=True, hide_index=True)
d1,d2,d3 = st.columns(3)
d1.metric("Density", f"{nx.density(G):.3f}")
d2.metric("Weakly connected components" if G.is_directed() else "Connected components",
          nx.number_weakly_connected_components(G) if G.is_directed() else nx.number_connected_components(G))
d3.metric("Average degree", f"{sum(dict(G.degree()).values())/G.number_of_nodes():.2f}")
st.plotly_chart(px.bar(deg, x="Location", y=["In-degree","Out-degree"],
                       barmode="group", title="Connectivity by location"),
                use_container_width=True)

# ---------------------------- Data export ----------------------------
st.subheader("9. Export network and results")
network_payload = {"directed":directed, "weight_unit":weight_unit,
                   "edges":[{"from":u,"to":v,"weight":float(w)}
                            for u,v,w in df[["From","To","Weight"]].itertuples(index=False,name=None)]}
e1,e2,e3 = st.columns(3)
e1.download_button("Download network (JSON)", json.dumps(network_payload,indent=2),
                   "distribution_network.json", "application/json", use_container_width=True)
e2.download_button("Download shortest distances (CSV)", all_df.to_csv(index=False).encode(),
                   "shortest_distances.csv", "text/csv", use_container_width=True)
if reachable:
    route_export = pd.DataFrame(path_edges(G,path))
    e3.download_button("Download selected route (CSV)", route_export.to_csv(index=False).encode(),
                       "optimal_route.csv", "text/csv", use_container_width=True)
else:
    e3.button("Selected route unavailable", disabled=True, use_container_width=True)

# ---------------------------- Theory ----------------------------
with st.expander("📘 Algorithm guide, assumptions and complexity"):
    st.markdown("""
**Dijkstra's algorithm** computes single-source shortest paths in a weighted graph with
non-negative edge weights. A priority queue repeatedly selects the unsettled vertex with
the smallest tentative distance. Its outgoing edges are relaxed: if travelling through the
selected vertex improves a neighbour's known distance, the distance and predecessor are updated.

**Relaxation rule**

For an edge `(u, v)` with weight `w(u,v)`:

`if dist[u] + w(u,v) < dist[v]:`
`    dist[v] = dist[u] + w(u,v)`
`    predecessor[v] = u`

**Why non-negative weights matter:** once a vertex with the smallest tentative distance is
removed from the priority queue, no later path can improve it when all edge weights are
non-negative. Negative edges invalidate this greedy finalization argument. The absence of
a negative cycle alone is not sufficient for Dijkstra; Bellman–Ford is appropriate when
negative edges may occur and negative cycles must be detected.

**Complexity:** with an adjacency list and binary heap, the usual bound is
`O((V + E) log V)` (often written `O(E log V)` for connected graphs), with
`O(V + E)` graph storage. Here `V` is the number of vertices and `E` is the number of edges.

**Interpretation:** weights must be comparable and additive. Do not combine kilometres,
hours and monetary costs in the same run unless they have first been converted into a
single meaningful generalized cost.
""")

st.caption("Educational decision-support prototype. Validate real-world route data, operational constraints and cost units before deployment.")
