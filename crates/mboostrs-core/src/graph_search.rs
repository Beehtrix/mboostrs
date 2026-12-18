//! Translation of a candidate causal graph into finite model specifications.

use serde_json::{json, Value};
use std::collections::BTreeSet;

type Edge = (usize, usize);

fn closure(n: usize, edges: &[Edge]) -> Vec<Vec<bool>> {
    let mut reach = vec![vec![false; n]; n];
    for &(a, b) in edges {
        reach[a][b] = true;
    }
    for k in 0..n {
        for a in 0..n {
            if reach[a][k] {
                for b in 0..n {
                    reach[a][b] |= reach[k][b];
                }
            }
        }
    }
    reach
}

struct OrientationSearch<'a> {
    n: usize,
    edges: &'a [Edge],
    allowed: &'a [Vec<bool>],
    exposure: usize,
    outcome: usize,
    limit: usize,
    visited: usize,
    controls: BTreeSet<Vec<usize>>,
}

impl OrientationSearch<'_> {
    fn visit(&mut self, remaining: &[Edge], directed: &mut Vec<Edge>) -> Result<(), String> {
        self.visited += 1;
        if self.visited > self.limit {
            return Err(format!(
                "orientation budget ({}) exceeded; constrain more edge directions",
                self.limit
            ));
        }
        let reach = closure(self.n, directed);
        if (0..self.n).any(|i| reach[i][i]) {
            return Ok(());
        }
        let Some((&(a, b), rest)) = remaining.split_first() else {
            // The exposure's parents block all backdoor paths in this DAG.
            // Do not control for an outcome upstream of exposure.
            if !reach[self.outcome][self.exposure] {
                let parents = (0..self.n)
                    .filter(|&x| directed.contains(&(x, self.exposure)) && x != self.outcome)
                    .collect();
                self.controls.insert(parents);
            }
            return Ok(());
        };
        for (src, dst) in [(a, b), (b, a)] {
            if !self.allowed[src][dst] || reach[dst][src] {
                continue;
            }
            // A new unshielded collider changes the equivalence class.
            let collider = directed.iter().any(|&(other, to)| {
                to == dst
                    && other != src
                    && !self.edges.contains(&(other, src))
                    && !self.edges.contains(&(src, other))
            });
            if !collider {
                directed.push((src, dst));
                self.visit(rest, directed)?;
                directed.pop();
            }
        }
        Ok(())
    }
}

/// Apply graph constraints, label the target neighborhood and enumerate valid adjustment sets.
#[allow(clippy::too_many_arguments)]
pub fn graph_candidates(
    nodes: &[String],
    directed: &[(String, String)],
    undirected: &[(String, String)],
    target: &str,
    exposure: Option<&str>,
    temporal: &[String],
    required: &[(String, String)],
    forbidden: &[(String, String)],
    orientation_budget: usize,
) -> Result<Value, String> {
    let n = nodes.len();
    if nodes.iter().collect::<BTreeSet<_>>().len() != n {
        return Err("graph nodes must be unique".into());
    }
    let index = |name: &str| {
        nodes
            .iter()
            .position(|x| x == name)
            .ok_or_else(|| format!("unknown graph node {name:?}"))
    };
    let convert = |edges: &[(String, String)]| -> Result<Vec<Edge>, String> {
        edges
            .iter()
            .map(|(a, b)| {
                let (a, b) = (index(a)?, index(b)?);
                if a == b {
                    return Err("a graph edge cannot join a node to itself".into());
                }
                Ok((a, b))
            })
            .collect()
    };
    let y = index(target)?;
    let x = exposure.map(index).transpose()?;
    if x == Some(y) {
        return Err("exposure and outcome must differ".into());
    }
    let order = temporal
        .iter()
        .map(|a| index(a))
        .collect::<Result<Vec<_>, _>>()?;
    if order.iter().collect::<BTreeSet<_>>().len() != order.len() {
        return Err("temporal order must name each node at most once".into());
    }
    let mut allowed = vec![vec![true; n]; n];
    for (i, &a) in order.iter().enumerate() {
        for &b in &order[i + 1..] {
            allowed[b][a] = false;
        }
    }
    for (a, b) in convert(forbidden)? {
        allowed[a][b] = false;
    }
    let required_names = required;
    let required = convert(required_names)?;
    if required.iter().any(|&(a, b)| !allowed[a][b]) {
        return Err("a required edge conflicts with the temporal order or a forbidden edge".into());
    }
    let mut arrows = convert(directed)?;
    // Analyst constraints override proposed edge directions.
    arrows.retain(|&(a, b)| allowed[a][b] && !required.contains(&(b, a)));
    arrows.extend(required);
    arrows.sort_unstable();
    arrows.dedup();
    let mut open = Vec::new();
    for (a, b) in convert(undirected)? {
        if arrows.contains(&(a, b)) || arrows.contains(&(b, a)) {
            continue;
        }
        match (allowed[a][b], allowed[b][a]) {
            (true, true) => open.push((a.min(b), a.max(b))),
            (true, false) => arrows.push((a, b)),
            (false, true) => arrows.push((b, a)),
            _ => (),
        }
    }
    open.sort_unstable();
    open.dedup();
    let reach = closure(n, &arrows);
    if (0..n).any(|i| reach[i][i]) {
        return Err("the directed candidate graph contains a cycle".into());
    }
    let parents: BTreeSet<_> = arrows
        .iter()
        .filter_map(|&(a, b)| (b == y).then_some(a))
        .collect();
    let children: BTreeSet<_> = arrows
        .iter()
        .filter_map(|&(a, b)| (a == y).then_some(b))
        .collect();
    let coparents: BTreeSet<_> = arrows
        .iter()
        .filter_map(|&(a, b)| (a != y && children.contains(&b)).then_some(a))
        .collect();
    let neighbors: BTreeSet<_> = open
        .iter()
        .filter_map(|&(a, b)| {
            if a == y {
                Some(b)
            } else if b == y {
                Some(a)
            } else {
                None
            }
        })
        .collect();
    let mut labels = Vec::new();
    for (i, name) in nodes.iter().enumerate().filter(|(i, _)| *i != y) {
        let mut roles = Vec::new();
        if parents.contains(&i) {
            roles.push("parent");
        }
        if children.contains(&i) {
            roles.push("child");
        }
        if coparents.contains(&i) {
            roles.push("co_parent");
        }
        if neighbors.contains(&i) {
            roles.push("undirected_neighbor");
        }
        if x.is_some_and(|x| reach[x][i] && reach[i][y]) {
            roles.push("mediator");
        }
        if !roles.is_empty() {
            labels.push(json!({"column": name, "roles":roles}));
        }
    }
    let mut adjacency = arrows.clone();
    adjacency.extend(&open);
    let (adjustment_sets, visited) = if let Some(x) = x {
        let mut search = OrientationSearch {
            n,
            edges: &adjacency,
            allowed: &allowed,
            exposure: x,
            outcome: y,
            limit: orientation_budget,
            visited: 0,
            controls: BTreeSet::new(),
        };
        search.visit(&open, &mut arrows.clone())?;
        let sets: Vec<Vec<&String>> = search
            .controls
            .into_iter()
            .map(|s| s.into_iter().map(|i| &nodes[i]).collect())
            .collect();
        (sets, search.visited)
    } else {
        (Vec::new(), 0)
    };
    let names = |edges: Vec<Edge>| -> Vec<_> {
        edges
            .into_iter()
            .map(|(a, b)| (&nodes[a], &nodes[b]))
            .collect()
    };
    Ok(
        json!({"variables": labels, "adjustment_sets": adjustment_sets, "orientation_states": visited,
              "directed": names(arrows), "undirected": names(open), "temporal_order": temporal,
              "required_edges": required_names, "forbidden_edges": forbidden}),
    )
}
