//! 移植元: https://maspypy.github.io/library/flow/min_cost_flow.hpp
//!         https://maspypy.github.io/library/flow/longest_shortest_path.hpp
//!         https://maspypy.github.io/library/flow/min_cost_b_flow.hpp
//!         https://maspypy.github.io/library/flow/dual_mcf.hpp
//!         https://maspypy.github.io/library/flow/cyclic_b_flow.hpp
//!         https://maspypy.github.io/library/flow/min_cost_matching_on_line.hpp
//!         https://maspypy.github.io/library/flow/unbalanced_transportation.hpp

use crate::convex::slope_trick::SlopeTrick;
use crate::graph::base::Graph;
use crate::graph::shortest_path::dijkstra;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

// region: MinCostFlow
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct McfEdge {
    pub frm: usize,
    pub to: usize,
    pub cap: i64,
    pub flow: i64,
    pub cost: i64,
}

/// 最小費用流(ACL を改変したもの)。ACL 版との違いは、流したあとのポテンシャルが取れることと、
/// `DAG = true` で負のコストを許すこと(1回目の最短路を DP で求める)。
/// `DAG = true` のときは、辺が番号の小さい頂点から大きい頂点へ向かい、source = 0、sink = n - 1 であること。
pub struct MinCostFlow<const DAG: bool> {
    n: usize,
    source: usize,
    sink: usize,
    edges: Vec<McfEdge>,
    potential: Vec<i64>,
}

impl<const DAG: bool> MinCostFlow<DAG> {
    const INF: i64 = 1 << 60;

    pub fn new(n: usize, source: usize, sink: usize) -> Self {
        assert!(source < n && sink < n && source != sink);
        Self {
            n,
            source,
            sink,
            edges: Vec::new(),
            potential: Vec::new(),
        }
    }

    /// 辺の番号を返す。
    pub fn add(&mut self, frm: usize, to: usize, cap: i64, cost: i64) -> usize {
        assert!(frm < self.n && to < self.n && 0 <= cap);
        assert!(DAG || 0 <= cost);
        assert!(!DAG || frm < to);
        self.edges.push(McfEdge {
            frm,
            to,
            cap,
            flow: 0,
            cost,
        });
        self.edges.len() - 1
    }

    pub fn edges(&self) -> &[McfEdge] {
        &self.edges
    }

    /// 流量 `flow_limit` まで流す。(流量, 費用)。
    pub fn flow(&mut self, flow_limit: i64) -> (i64, i64) {
        *self.slope(flow_limit).last().unwrap()
    }

    /// 「流量を増やしたときの最小費用」の折れ線の頂点列。
    pub fn slope(&mut self, flow_limit: i64) -> Vec<(i64, i64)> {
        self.slope_inner(flow_limit, false)
    }

    /// 流量の指定なしで、費用の増分(1 単位流すときの最短路の長さ)が 0 以上になる手前まで流す。(流量, 費用)。
    /// 費用は流量について下に凸なので、これが「流す量を自由に選んだときの費用の最小値」になる(利益つきの流量問題向け)。
    /// `DAG = false` では辺の費用が非負なので何も流れない。
    pub fn flow_until_nonnegative(&mut self) -> (i64, i64) {
        *self.slope_inner(Self::INF, true).last().unwrap()
    }

    fn slope_inner(&mut self, flow_limit: i64, stop_nonneg: bool) -> Vec<(i64, i64)> {
        let (n, m, source, sink) = (self.n, self.edges.len(), self.source, self.sink);
        assert!(!DAG || (source == 0 && sink == n - 1));
        let mut start = vec![0usize; n + 1];
        for e in &self.edges {
            start[e.frm + 1] += 1;
            start[e.to + 1] += 1;
        }
        for v in 0..n {
            start[v + 1] += start[v];
        }
        let mut counter = start.clone();
        // (行き先, 逆辺の位置, 残り容量, コスト)
        let mut elist = vec![(0usize, 0usize, 0i64, 0i64); 2 * m];
        let mut edge_idx = vec![0usize; m];
        for (i, e) in self.edges.iter().enumerate() {
            let a = counter[e.frm];
            counter[e.frm] += 1;
            let b = counter[e.to];
            counter[e.to] += 1;
            elist[a] = (e.to, b, e.cap - e.flow, e.cost);
            elist[b] = (e.frm, a, e.flow, -e.cost);
            edge_idx[i] = a;
        }

        let mut dual = vec![0i64; n];
        let mut dist = vec![0i64; n];
        let mut prev_e = vec![0usize; n];
        let mut vis = vec![false; n];
        let mut que_min: Vec<usize> = Vec::new();
        let mut que: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();

        // 最短路を求めて双対変数を更新する。sink に届かなければ false
        let mut dual_ref = |elist: &[(usize, usize, i64, i64)],
                            dual: &mut [i64],
                            dist: &mut [i64],
                            prev_e: &mut [usize],
                            by_dp: bool|
         -> bool {
            dist.fill(Self::INF);
            vis.fill(false);
            dist[source] = 0;
            macro_rules! relax {
                ($v:expr, $to:ident, $d:ident, $dv:ident, $on:block) => {{
                    let v = $v;
                    let (dual_v, $dv) = (dual[v], dist[v]);
                    for &($to, rev, cap, cost) in &elist[start[v]..start[v + 1]] {
                        if cap == 0 {
                            continue;
                        }
                        let c = cost - dual[$to] + dual_v;
                        if dist[$to] > $dv + c {
                            let $d = $dv + c;
                            dist[$to] = $d;
                            prev_e[$to] = rev;
                            $on
                        }
                    }
                }};
            }
            if by_dp {
                vis[source] = true;
                for v in 0..n {
                    if !vis[v] {
                        continue;
                    }
                    relax!(v, to, _d, _dv, {
                        vis[to] = true;
                    });
                }
            } else {
                que_min.clear();
                que.clear();
                que_min.push(source);
                loop {
                    let v = if let Some(v) = que_min.pop() {
                        v
                    } else if let Some(Reverse((_, v))) = que.pop() {
                        v
                    } else {
                        break;
                    };
                    if vis[v] {
                        continue;
                    }
                    vis[v] = true;
                    if v == sink {
                        break;
                    }
                    relax!(v, to, d, dv, {
                        if d == dv {
                            que_min.push(to);
                        } else {
                            que.push(Reverse((d, to)));
                        }
                    });
                }
            }
            if !vis[sink] {
                return false;
            }
            // sink で打ち切った Dijkstra なので、確定した頂点だけ dist[sink] との差で下げる。
            // こうすると、残余グラフの辺の簡約コストが非負のまま保たれる
            for v in 0..n {
                if vis[v] {
                    dual[v] -= dist[sink] - dist[v];
                }
            }
            true
        };

        let (mut flow, mut cost) = (0i64, 0i64);
        // 元は -1 で初期化するが、負のコストを許す DAG 版では最初の傾きが -1 になりうる
        let mut prev_cost_per_flow = None;
        let mut result = vec![(0i64, 0i64)];
        while flow < flow_limit {
            if !dual_ref(&elist, &mut dual, &mut dist, &mut prev_e, DAG && flow == 0) {
                break;
            }
            let d = -dual[source];
            if stop_nonneg && d >= 0 {
                break;
            }
            let mut c = flow_limit - flow;
            let mut v = sink;
            while v != source {
                c = c.min(elist[elist[prev_e[v]].1].2);
                v = elist[prev_e[v]].0;
            }
            let mut v = sink;
            while v != source {
                let i = prev_e[v];
                elist[i].2 += c;
                let r = elist[i].1;
                elist[r].2 -= c;
                v = elist[i].0;
            }
            flow += c;
            cost += c * d;
            if prev_cost_per_flow == Some(d) {
                result.pop();
            }
            result.push((flow, cost));
            prev_cost_per_flow = Some(d);
        }
        dual_ref(&elist, &mut dual, &mut dist, &mut prev_e, false);
        self.potential = dual;
        for i in 0..m {
            self.edges[i].flow = self.edges[i].cap - elist[edge_idx[i]].2;
        }
        result
    }

    /// 流した結果を source から sink への単純パスに分ける。(流量, 頂点の列) の組で返し、同じ道を通る分は 1 組にまとめる。
    /// 流量が大きくても組の数は辺の数程度で済む(1 本ずつ分けると流量に比例して時間もメモリも増える)。$O(M (N + M))$ 程度。
    pub fn path_decomposition(&self) -> Vec<(i64, Vec<usize>)> {
        let mut to = vec![Vec::new(); self.n];
        for e in &self.edges {
            if e.flow > 0 {
                to[e.frm].push((e.to, e.flow));
            }
        }
        let mut res = Vec::new();
        let mut vis = vec![false; self.n];
        while !to[self.source].is_empty() {
            let mut path = vec![self.source];
            vis[self.source] = true;
            while *path.last().unwrap() != self.sink {
                let u = *path.last().unwrap();
                let nxt = to[u].last().unwrap().0;
                if vis[nxt] {
                    // 閉路は捨てる。閉路上の辺の残り流量の最小だけまとめて打ち消してから、nxt まで戻る
                    let k = path.iter().position(|&v| v == nxt).unwrap();
                    let m = path[k..].iter().map(|&v| to[v].last().unwrap().1).min().unwrap();
                    for &v in &path[k..] {
                        let top = to[v].last_mut().unwrap();
                        top.1 -= m;
                        if top.1 == 0 {
                            to[v].pop();
                        }
                    }
                    for &v in &path[k + 1..] {
                        vis[v] = false;
                    }
                    path.truncate(k + 1);
                } else {
                    path.push(nxt);
                    vis[nxt] = true;
                }
            }
            let m = path[..path.len() - 1].iter().map(|&v| to[v].last().unwrap().1).min().unwrap();
            for &v in &path[..path.len() - 1] {
                let top = to[v].last_mut().unwrap();
                top.1 -= m;
                if top.1 == 0 {
                    to[v].pop();
                }
            }
            for &v in &path {
                vis[v] = false;
            }
            res.push((m, path));
        }
        res
    }

    /// 最後に `flow` / `slope` を呼んだあとのポテンシャル p。
    /// source から残余グラフで届く範囲では、残りのある辺 (u, v, cost) について p[v] - p[u] <= cost。
    pub fn get_potentials(&self) -> &[i64] {
        &self.potential
    }
}
// endregion

// region: LongestShortestPath requires=MinCostFlow,Dijkstra
/// 辺を伸ばして s から t への最短距離を目標以上にするときの、費用の最小値。
/// 辺ごとに「今の長さ」と「長さを 1 伸ばす費用」を与える。最小費用流の双対。
/// `DAG = true` なら負の長さも許す(辺は番号の小さい頂点から大きい頂点へ、s = 0、t = n - 1)。
pub struct LongestShortestPath<const DAG: bool> {
    n: usize,
    s: usize,
    t: usize,
    flow: i64,
    target: i64,
    solved: bool,
    dat: Vec<(usize, usize, i64, i64)>,
    pot: Vec<i64>,
}

impl<const DAG: bool> LongestShortestPath<DAG> {
    pub fn new(n: usize, s: usize, t: usize) -> Self {
        Self {
            n,
            s,
            t,
            flow: 0,
            target: 0,
            solved: false,
            dat: Vec::new(),
            pot: Vec::new(),
        }
    }

    /// 辺 frm → to。今の長さ `length`、長さを 1 伸ばす費用 `cost`。
    pub fn add(&mut self, frm: usize, to: usize, length: i64, cost: i64) {
        assert!(frm < self.n && to < self.n && !self.solved);
        assert!(!DAG || frm < to);
        self.dat.push((frm, to, length, cost));
    }

    /// 伸ばす前の s から t への最短距離。届かなければ `None`。
    pub fn init_dist(&self) -> Option<i64> {
        if DAG {
            let mut dist = vec![None::<i64>; self.n];
            dist[self.s] = Some(0);
            let mut es = self.dat.clone();
            es.sort_unstable();
            for (a, b, c, _) in es {
                if let Some(d) = dist[a] {
                    if dist[b].is_none_or(|x| d + c < x) {
                        dist[b] = Some(d + c);
                    }
                }
            }
            return dist[self.t];
        }
        dijkstra(
            &self.build_graph(self.dat.iter().map(|&(a, b, c, _)| (a, b, c))),
            self.s,
        )
        .0[self.t]
    }

    /// 距離を `target_length` 以上にするための最小費用。
    pub fn solve_by_target_length(&mut self, target_length: i64) -> i64 {
        assert!(!self.solved && self.init_dist().is_some_and(|d| target_length >= d));
        self.solved = true;
        self.target = target_length;
        let mut g = self.build_mcf();
        let mut ans = -(1i64 << 60);
        for (x, y) in g.slope(1 << 60) {
            if ans < x * target_length - y {
                ans = x * target_length - y;
                self.flow = x;
            }
        }
        ans
    }

    /// 最適解のポテンシャル。辺 (frm, to) の伸ばしたあとの長さは max(length, p[to] - p[frm])。
    pub fn get_potentials(&mut self) -> &[i64] {
        assert!(self.solved);
        if !self.pot.is_empty() {
            return &self.pot;
        }
        let (n, s, t, l) = (self.n, self.s, self.t, self.target);
        let mut g = self.build_mcf();
        g.flow(self.flow);
        let mut pot = g.get_potentials().to_vec();
        let mut arcs = Vec::new();
        for e in g.edges() {
            if e.cap > e.flow {
                arcs.push((e.frm, e.to, e.cost + pot[e.frm] - pot[e.to]));
            }
            if e.flow > 0 {
                arcs.push((e.to, e.frm, -e.cost + pot[e.to] - pot[e.frm]));
            }
        }
        arcs.push((s, t, l + pot[s] - pot[t]));
        arcs.push((t, s, -l + pot[t] - pot[s]));
        let dist = dijkstra(&self.build_graph(arcs.into_iter()), s).0;
        for v in 0..n {
            if let Some(d) = dist[v] {
                pot[v] += d;
            }
        }
        // 残余グラフで s から届かない頂点は流れに関わらない。その中の辺を伸ばさず、届く側へ出る辺も伸ばさない値を置く
        // (元の実装は ∞ を足す)
        let top = (0..n).filter(|&v| dist[v].is_some()).map(|v| pot[v]).max().unwrap();
        for v in 0..n {
            if dist[v].is_none() {
                pot[v] = top;
            }
        }
        if DAG {
            let mut es = self.dat.clone();
            es.sort_unstable_by_key(|e| Reverse(e.0));
            for (a, b, c, _) in es {
                if dist[a].is_none() {
                    pot[a] = pot[a].max(pot[b] - c);
                }
            }
        }
        self.pot = pot;
        &self.pot
    }

    /// 伸ばしたあとの各辺の長さ(`add` した順)。
    pub fn get_edges(&mut self) -> Vec<i64> {
        self.get_potentials();
        self.dat
            .iter()
            .map(|&(a, b, c, _)| c.max(self.pot[b] - self.pot[a]))
            .collect()
    }

    fn build_mcf(&self) -> MinCostFlow<DAG> {
        let mut g = MinCostFlow::<DAG>::new(self.n, self.s, self.t);
        for &(a, b, length, cost) in &self.dat {
            g.add(a, b, cost, length);
        }
        g
    }

    fn build_graph(&self, es: impl Iterator<Item = (usize, usize, i64)>) -> Graph<i64, true> {
        let mut g = Graph::new(self.n);
        for (a, b, c) in es {
            g.add(a, b, c);
        }
        g.build();
        g
    }
}
// endregion

// region: MinCostBFlow
struct BEdge {
    frm: u32,
    to: u32,
    flow: i64,
    cap: i64,
    cost: i64,
    rev: u32,
}

/// `MinCostBFlow::get_edges` が返す辺の情報。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BFlowEdge {
    pub frm: usize,
    pub to: usize,
    pub flow: i64,
    pub lower: i64,
    pub upper: i64,
    pub cost: i64,
}

/// 最小費用 b-フロー。頂点ごとの湧き出し・吸い込みと、辺ごとの流量の下限・上限を与えて、
/// 全部を満たす流れのうち費用が最小のものを求める。負のコスト、負閉路があってもよい。
/// 容量スケーリングで $O(M^2 \log U \log N)$ 程度(U は容量の最大)。容量に巨大な値を入れると壊れやすい。
pub struct MinCostBFlow {
    n: usize,
    g: Vec<Vec<BEdge>>,
    b: Vec<i64>,
    potential: Vec<i64>,
    dist: Vec<i64>,
    parent: Vec<Option<(u32, u32)>>,
    excess_vs: Vec<u32>,
    deficit_vs: Vec<u32>,
    farthest: i64,
    edges: Vec<(u32, u32)>,
}

impl MinCostBFlow {
    const UNREACHABLE: i64 = i64::MAX;

    pub fn new(n: usize) -> Self {
        Self {
            n,
            g: (0..n).map(|_| Vec::new()).collect(),
            b: vec![0; n],
            potential: Vec::new(),
            dist: Vec::new(),
            parent: Vec::new(),
            excess_vs: Vec::new(),
            deficit_vs: Vec::new(),
            farthest: 0,
            edges: Vec::new(),
        }
    }

    pub fn add_vertex(&mut self) -> usize {
        self.n += 1;
        self.g.push(Vec::new());
        self.b.push(0);
        self.n - 1
    }

    /// 辺 frm → to。流量は lo 以上 hi 以下、1 流すごとに cost。
    pub fn add(&mut self, frm: usize, to: usize, lo: i64, hi: i64, cost: i64) {
        assert!(lo <= hi);
        let e = self.g[frm].len() as u32;
        let re = if frm == to { e + 1 } else { self.g[to].len() as u32 };
        self.g[frm].push(BEdge {
            frm: frm as u32,
            to: to as u32,
            flow: 0,
            cap: hi,
            cost,
            rev: re,
        });
        self.g[to].push(BEdge {
            frm: to as u32,
            to: frm as u32,
            flow: 0,
            cap: -lo,
            cost: -cost,
            rev: e,
        });
        self.edges.push((frm as u32, e));
    }

    /// v から `amount` だけ湧き出す。
    pub fn add_source(&mut self, v: usize, amount: i64) {
        self.b[v] += amount;
    }

    /// v で `amount` だけ吸い込む。
    pub fn add_sink(&mut self, v: usize, amount: i64) {
        self.b[v] -= amount;
    }

    fn push(&mut self, v: usize, e: usize, amount: i64) {
        self.g[v][e].flow += amount;
        let (to, rev) = (self.g[v][e].to as usize, self.g[v][e].rev as usize);
        self.g[to][rev].flow -= amount;
    }

    fn dual(&mut self, delta: i64) -> bool {
        let n = self.n;
        self.dist.clear();
        self.dist.resize(n, Self::UNREACHABLE);
        self.parent.clear();
        self.parent.resize(n, None);
        let b = &self.b;
        self.excess_vs.retain(|&v| b[v as usize] >= delta);
        self.deficit_vs.retain(|&v| b[v as usize] <= -delta);
        let mut pq = BinaryHeap::new();
        for &v in &self.excess_vs {
            self.dist[v as usize] = 0;
            pq.push(Reverse((0i64, v)));
        }
        self.farthest = 0;
        let mut deficit_count = 0;
        while let Some(Reverse((d, u))) = pq.pop() {
            let u = u as usize;
            if self.dist[u] < d {
                continue;
            }
            self.farthest = d;
            if self.b[u] <= -delta {
                deficit_count += 1;
            }
            if deficit_count >= self.deficit_vs.len() {
                break;
            }
            for (i, e) in self.g[u].iter().enumerate() {
                if e.cap - e.flow < delta {
                    continue;
                }
                let v = e.to as usize;
                let nd = d + e.cost + self.potential[u] - self.potential[v];
                if nd >= self.dist[v] {
                    continue;
                }
                self.dist[v] = nd;
                pq.push(Reverse((nd, v as u32)));
                self.parent[v] = Some((u as u32, i as u32));
            }
        }
        // 打ち切った距離 farthest より遠い頂点は確定していないので、farthest で頭打ちにして簡約コストを非負に保つ
        for v in 0..n {
            self.potential[v] += self.dist[v].min(self.farthest);
        }
        deficit_count > 0
    }

    fn primal(&mut self, delta: i64) {
        for i in 0..self.deficit_vs.len() {
            let t = self.deficit_vs[i] as usize;
            if self.dist[t] > self.farthest {
                continue;
            }
            let mut f = -self.b[t];
            let mut v = t;
            while let Some((u, e)) = self.parent[v] {
                if f < delta {
                    break;
                }
                let ed = &self.g[u as usize][e as usize];
                f = f.min(ed.cap - ed.flow);
                v = u as usize;
            }
            f = f.min(self.b[v]);
            if f < delta {
                continue;
            }
            v = t;
            while let Some((u, e)) = self.parent[v] {
                self.push(u as usize, e as usize, f);
                self.parent[v] = None;
                v = u as usize;
            }
            self.b[t] += f;
            self.b[v] -= f;
        }
    }

    fn saturate_negative(&mut self, delta: i64) {
        self.excess_vs.clear();
        self.deficit_vs.clear();
        for v in 0..self.n {
            for i in 0..self.g[v].len() {
                let e = &self.g[v][i];
                let rcap = e.cap - e.flow;
                let to = e.to as usize;
                let rcost = e.cost + self.potential[v] - self.potential[to];
                if rcost < 0 && rcap >= delta {
                    self.push(v, i, rcap);
                    self.b[v] -= rcap;
                    self.b[to] += rcap;
                }
            }
        }
        for v in 0..self.n {
            if self.b[v] > 0 {
                self.excess_vs.push(v as u32);
            } else if self.b[v] < 0 {
                self.deficit_vs.push(v as u32);
            }
        }
    }

    /// 最小費用を返す。条件を満たす流れがなければ `None`。
    pub fn solve(&mut self) -> Option<i128> {
        self.potential.resize(self.n, 0);
        // 逆辺の容量は -lo なので、rcap < 0 は流量が下限に届いていない辺。先に下限まで流し、過不足を b に付け替える
        for v in 0..self.n {
            for i in 0..self.g[v].len() {
                let e = &self.g[v][i];
                let (rcap, to) = (e.cap - e.flow, e.to as usize);
                if rcap < 0 {
                    self.push(v, i, rcap);
                    self.b[v] -= rcap;
                    self.b[to] += rcap;
                }
            }
        }
        let inf_flow = self
            .g
            .iter()
            .flatten()
            .map(|e| e.cap - e.flow)
            .max()
            .unwrap_or(1)
            .max(1);
        let mut delta = 1i64;
        while delta <= inf_flow {
            delta *= 2;
        }
        delta /= 2;
        while delta > 0 {
            self.saturate_negative(delta);
            while self.dual(delta) {
                self.primal(delta);
            }
            delta /= 2;
        }
        if self.excess_vs.is_empty() && self.deficit_vs.is_empty() {
            Some(
                self.g
                    .iter()
                    .flatten()
                    .map(|e| e.flow as i128 * e.cost as i128)
                    .sum::<i128>()
                    / 2,
            )
        } else {
            None
        }
    }

    /// `solve` のあとに呼ぶ。残りのある辺 (u, v, cost) すべてで p[v] <= p[u] + cost となる p(すべて 0 以下)。$O(NM)$。
    pub fn get_potential(&mut self) -> Vec<i64> {
        self.potential.fill(0);
        for _ in 0..self.n {
            for es in &self.g {
                for e in es {
                    if e.cap - e.flow > 0 {
                        let (frm, to) = (e.frm as usize, e.to as usize);
                        self.potential[to] = self.potential[to].min(self.potential[frm] + e.cost);
                    }
                }
            }
        }
        self.potential.clone()
    }

    /// `add` した順の辺と、その流量。
    pub fn get_edges(&self) -> Vec<BFlowEdge> {
        self.edges
            .iter()
            .map(|&(v, e)| {
                let ed = &self.g[v as usize][e as usize];
                let rev = &self.g[ed.to as usize][ed.rev as usize];
                BFlowEdge {
                    frm: v as usize,
                    to: ed.to as usize,
                    flow: ed.flow,
                    lower: -rev.cap,
                    upper: ed.cap,
                    cost: ed.cost,
                }
            })
            .collect()
    }
}
// endregion

// region: DualMcf requires=MinCostBFlow
/// 最小費用流の双対。整数の変数 p[v] について
/// Σ b[v] p[v] + Σ c[uv] max(0, p[v] - p[u] - w[uv]) を最小にする(Σ b[v] = 0、c[uv] >= 0)。
pub struct DualMcf {
    g: MinCostBFlow,
    /// 制約の罰金を決めるための、b と c の絶対値の和。
    bound: i64,
    constraints: Vec<(usize, usize, i64)>,
}

impl DualMcf {
    pub fn new(n: usize) -> Self {
        Self {
            g: MinCostBFlow::new(n),
            bound: 0,
            constraints: Vec::new(),
        }
    }

    /// b p[v] を足す。
    pub fn add_b(&mut self, v: usize, b: i64) {
        self.bound = self.bound.saturating_add(b.abs());
        self.g.add_source(v, b);
    }

    /// c max(0, p[v] - p[u] - w) を足す。
    pub fn add_c(&mut self, u: usize, v: usize, w: i64, c: i64) {
        assert!(c >= 0, "DualMcf::add_c: c は 0 以上");
        self.bound = self.bound.saturating_add(c);
        self.g.add(u, v, 0, c, w);
    }

    /// 制約 p[v] - p[u] <= w を足す。
    /// 固定の罰金だと、制約を破る得のほうが大きいときに破った解が返ってしまう。そのため罰金(= 辺の容量)は `solve` のときに、
    /// 最適解で 1 辺に流れうる量の上限(b と c の絶対値の和)より大きく決める。
    pub fn add_constraint(&mut self, u: usize, v: usize, w: i64) {
        self.constraints.push((u, v, w));
    }

    /// (最小値, p)。下に有界でなければ、または制約を同時に満たせなければ `None`。`add_*` を全部足したあとで 1 回だけ呼ぶ。
    pub fn solve(&mut self) -> Option<(i128, Vec<i64>)> {
        let k = self.constraints.len() as i64;
        let big = self.bound.saturating_add(1);
        // 流量の合計が i64 に収まらないと solver の内部で溢れる
        assert!(big <= (1 << 60) / (k + 1), "DualMcf::solve: b, c の和が大きすぎる");
        for &(u, v, w) in &self.constraints {
            self.g.add(u, v, 0, big, w);
        }
        let val = self.g.solve()?;
        let p = self.g.get_potential();
        // 制約が矛盾していると、罰金の辺が飽和したまま最適になる。そのとき制約を破った p が返るので、ここで弾く
        if self.constraints.iter().any(|&(u, v, w)| p[v] as i128 - p[u] as i128 > w as i128) {
            return None;
        }
        Some((-val, p))
    }
}
// endregion

// region: CyclicBFlow
/// 円環上の最小費用流。頂点 i の湧き出しが `supply[i]`(負なら吸い込み、和は 0)、
/// i と i + 1 の間をどちら向きに運んでも 1 あたり `cost[i]`(`cost[N - 1]` は N - 1 と 0 の間)。
/// 「N - 1 から 0 へ運ぶ量」について凸なので二分探索する。$O(N \log \sum|supply|)$。
pub fn cyclic_b_flow(supply: &[i64], cost: &[i64]) -> i64 {
    let n = supply.len();
    if n == 0 {
        return 0;
    }
    assert_eq!(supply.iter().sum::<i64>(), 0);
    let f = |mut x: i64| -> i64 {
        let mut res = x.abs() * cost[n - 1];
        for i in 0..n - 1 {
            x += supply[i];
            res += x.abs() * cost[i];
        }
        res
    };
    let lim = 5 + supply.iter().map(|&x| x.max(0)).sum::<i64>();
    let (mut ok, mut ng) = (lim, -lim);
    while ok - ng > 1 {
        let x = (ok + ng) / 2;
        if f(x) <= f(x + 1) {
            ok = x;
        } else {
            ng = x;
        }
    }
    f(ok)
}
// endregion

// region: MinCostMatchingOnLine requires=SlopeTrick
/// 座標 i に a[i] 個の荷物、座標 i に b[i] 個までの受け入れ先がある(Σa <= Σb)。
/// 全部の荷物を受け入れ先へ運ぶ移動距離の和の最小値。$O(N \log N)$。
pub fn min_cost_matching_on_line(a: &[i64], b: &[i64]) -> i64 {
    assert!(a.iter().sum::<i64>() <= b.iter().sum::<i64>());
    let n = a.len();
    let mut f = SlopeTrick::new();
    for _ in 0..=n {
        f.add_a_minus_x(0);
    }
    for i in 0..n {
        f.shift(a[i] - b[i]);
        f.clear_right();
        f.add_abs(0);
    }
    f.eval(0) as i64
}
// endregion

// region: UnbalancedTransportation
type EdgeHeap = BinaryHeap<Reverse<(i64, usize)>>;

/// 左に K 頂点、右に N 頂点の二部グラフの最小費用流で、K が小さいとき向け。
/// 左の頂点 a は `supply[a]` 本まで、右の頂点は 1 本ずつ使える。$O((K^2 \log N + K^3) N)$。
pub struct UnbalancedTransportation {
    k: usize,
    n: usize,
    supply: Vec<i64>,
    cost: Vec<Vec<Option<i64>>>,
    /// 右の頂点が今つながっている左の頂点。
    pub frm: Vec<Option<usize>>,
}

impl UnbalancedTransportation {
    pub fn new(k: usize, n: usize, supply: &[i64]) -> Self {
        assert!(supply.len() == k && supply.iter().sum::<i64>() >= n as i64);
        Self {
            k,
            n,
            supply: supply.to_vec(),
            cost: vec![vec![None; n]; k],
            frm: vec![None; n],
        }
    }

    /// 左 a と右 b を費用 c の辺で結ぶ。
    pub fn add(&mut self, a: usize, b: usize, c: i64) {
        self.cost[a][b] = Some(c);
    }

    /// res[f] = 流量 f のときの最小費用。流せる最大の流量まで。
    pub fn calc(&mut self) -> Vec<i64> {
        type Q = BinaryHeap<Reverse<(i64, usize)>>;
        let (k, n) = (self.k, self.n);
        let mut res = vec![0i64];
        let mut mcf = 0i64;
        let mut edge: Vec<Vec<Q>> = vec![vec![Q::new(); k]; k];
        let mut unused: Vec<Q> = vec![Q::new(); k];
        for a in 0..k {
            for b in 0..n {
                if let Some(c) = self.cost[a][b] {
                    unused[a].push(Reverse((c, b)));
                }
            }
        }
        while res.len() < n + 1 {
            for que in unused.iter_mut() {
                while que.peek().is_some_and(|&Reverse((_, b))| self.frm[b].is_some()) {
                    que.pop();
                }
            }
            for a in 0..k {
                for b in 0..k {
                    while edge[a][b].peek().is_some_and(|&Reverse((_, c))| self.frm[c] != Some(b)) {
                        edge[a][b].pop();
                    }
                }
            }
            // 左の頂点どうしの「付け替え」のグラフで、余りのある頂点からの最短路(負辺あり、負閉路なし)
            let mut dist = vec![None::<i64>; k];
            let mut in_que = vec![false; k];
            let mut que = VecDeque::new();
            let mut par = vec![None::<usize>; k];
            for v in 0..k {
                if self.supply[v] > 0 {
                    dist[v] = Some(0);
                    in_que[v] = true;
                    que.push_back(v);
                }
            }
            while let Some(v) = que.pop_front() {
                in_que[v] = false;
                let dv = dist[v].unwrap();
                for to in 0..k {
                    let Some(&Reverse((c, _))) = edge[v][to].peek() else {
                        continue;
                    };
                    if dist[to].is_none_or(|x| dv + c < x) {
                        dist[to] = Some(dv + c);
                        par[to] = Some(v);
                        if !in_que[to] {
                            in_que[to] = true;
                            que.push_back(to);
                        }
                    }
                }
            }
            let best = (0..k).filter_map(|v| Some((dist[v]? + unused[v].peek()?.0.0, v))).min();
            let Some((_, best)) = best else { break };
            let mut v = best;
            let b = unused[v].peek().unwrap().0.1;
            self.rematch(v, b, &mut mcf, &mut edge);
            while let Some(p) = par[v] {
                let b = edge[p][v].peek().unwrap().0.1;
                self.rematch(p, b, &mut mcf, &mut edge);
                v = p;
            }
            self.supply[v] -= 1;
            res.push(mcf);
        }
        res
    }

    fn rematch(&mut self, a: usize, b: usize, mcf: &mut i64, edge: &mut [Vec<EdgeHeap>]) {
        if let Some(c) = self.frm[b] {
            *mcf -= self.cost[c][b].unwrap();
        }
        self.frm[b] = Some(a);
        let cab = self.cost[a][b].unwrap();
        *mcf += cab;
        for v in 0..self.k {
            if v != a {
                if let Some(c) = self.cost[v][b] {
                    edge[v][a].push(Reverse((c - cab, b)));
                }
            }
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::misc::hungarian;
    use crate::random::rng;
    use ac_library::MinCostFlowGraph;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    #[test]
    fn min_cost_flow_vs_acl() {
        for _ in 0..2000 {
            let n = 2 + rng(5) as usize;
            let m = rng(10) as usize;
            let (s, t) = (0, n - 1);
            let mut g = MinCostFlow::<false>::new(n, s, t);
            let mut h = MinCostFlowGraph::<i64>::new(n);
            let mut es = Vec::new();
            for _ in 0..m {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                if a == b {
                    continue;
                }
                let (cap, cost) = (rnd(0, 4), rnd(0, 5));
                g.add(a, b, cap, cost);
                h.add_edge(a, b, cap, cost);
                es.push((a, b, cap, cost));
            }
            let lim = rnd(0, 8);
            let sl = g.slope(lim);
            assert_eq!(sl, h.slope(s, t, lim));
            let (f, c) = *sl.last().unwrap();
            // 流量保存と費用
            let mut bal = vec![0i64; n];
            let mut cost = 0;
            for e in g.edges() {
                assert!(0 <= e.flow && e.flow <= e.cap);
                bal[e.frm] -= e.flow;
                bal[e.to] += e.flow;
                cost += e.flow * e.cost;
            }
            assert_eq!(cost, c);
            for v in 0..n {
                assert_eq!(
                    bal[v],
                    if v == s {
                        -f
                    } else if v == t {
                        f
                    } else {
                        0
                    }
                );
            }
            let paths = g.path_decomposition();
            assert_eq!(paths.iter().map(|p| p.0).sum::<i64>(), f);
            for (amount, p) in &paths {
                assert!(*amount > 0);
                assert_eq!((p[0], *p.last().unwrap()), (s, t));
                let mut q = p.clone();
                q.sort_unstable();
                q.dedup();
                assert_eq!(q.len(), p.len());
            }
        }
    }

    #[test]
    fn flow_until_nonnegative_vs_slope() {
        for _ in 0..2000 {
            let n = 2 + rng(5) as usize;
            let mut g = MinCostFlow::<true>::new(n, 0, n - 1);
            let mut h = MinCostFlow::<true>::new(n, 0, n - 1);
            for _ in 0..rng(10) {
                let a = rng(n as u64 - 1) as usize;
                let b = a + 1 + rng((n - 1 - a) as u64) as usize;
                let (cap, cost) = (rnd(0, 4), rnd(-5, 6));
                g.add(a, b, cap, cost);
                h.add(a, b, cap, cost);
            }
            // 折れ線の頂点のうち費用が最小のもの。最小が複数あるときは流量が小さい方(0 以上の増分では流さない)
            let want = h.slope(1 << 60).into_iter().min_by_key(|&(f, c)| (c, f)).unwrap();
            assert_eq!(g.flow_until_nonnegative(), want);
        }
    }

    #[test]
    fn path_decomposition_large_flow() {
        let big = 1i64 << 40;
        let mut g = MinCostFlow::<false>::new(3, 0, 2);
        g.add(0, 1, big, 1);
        g.add(1, 2, big, 1);
        assert_eq!(g.flow(big), (big, 2 * big));
        assert_eq!(g.path_decomposition(), vec![(big, vec![0, 1, 2])]);
    }

    #[test]
    fn min_cost_flow_dag_negative() {
        for _ in 0..2000 {
            let n = 2 + rng(5) as usize;
            let m = rng(10) as usize;
            let mut g = MinCostFlow::<true>::new(n, 0, n - 1);
            // 負辺は、コストに 10 * (to - frm) を足すと消える(どの 0 → n-1 パスも合計 10 (n-1) 増える)
            let mut h = MinCostFlowGraph::<i64>::new(n);
            for _ in 0..m {
                let a = rng(n as u64 - 1) as usize;
                let b = a + 1 + rng((n - 1 - a) as u64) as usize;
                let (cap, cost) = (rnd(0, 4), rnd(-5, 6));
                g.add(a, b, cap, cost);
                h.add_edge(a, b, cap, cost + 10 * (b - a) as i64);
            }
            let lim = rnd(0, 8);
            let sl = g.slope(lim);
            let want: Vec<(i64, i64)> = h
                .slope(0, n - 1, lim)
                .into_iter()
                .map(|(f, c)| (f, c - 10 * (n as i64 - 1) * f))
                .collect();
            assert_eq!(sl, want);
        }
    }

    fn run_lsp<const DAG: bool>() {
        let mut solved = 0;
        for _ in 0..1500 {
            let n = 2 + rng(4) as usize;
            let m = 1 + rng(6) as usize;
            let (s, t) = if DAG {
                (0, n - 1)
            } else {
                (rng(n as u64) as usize, rng(n as u64) as usize)
            };
            if s == t {
                continue;
            }
            let mut es = Vec::new();
            for _ in 0..m {
                let (a, b) = if DAG {
                    let a = rng(n as u64 - 1) as usize;
                    (a, a + 1 + rng((n - 1 - a) as u64) as usize)
                } else {
                    (rng(n as u64) as usize, rng(n as u64) as usize)
                };
                es.push((a, b, if DAG { rnd(-3, 4) } else { rnd(0, 4) }, rnd(0, 4)));
            }
            let dist = |len: &[i64]| -> Option<i64> {
                let mut d = vec![None::<i64>; n];
                d[s] = Some(0);
                for _ in 0..n {
                    for (i, &(a, b, _, _)) in es.iter().enumerate() {
                        if let Some(x) = d[a] {
                            if d[b].is_none_or(|y| x + len[i] < y) {
                                d[b] = Some(x + len[i]);
                            }
                        }
                    }
                }
                d[t]
            };
            let base: Vec<i64> = es.iter().map(|e| e.2).collect();
            let Some(d0) = dist(&base) else { continue };
            let target = d0 + rnd(0, 4);
            let mut best = i64::MAX;
            let mut len = base.clone();
            let mut code = 0u32;
            'outer: loop {
                let mut c = code;
                let mut cost = 0;
                for i in 0..m {
                    len[i] = base[i] + (c % 4) as i64;
                    cost += (c % 4) as i64 * es[i].3;
                    c /= 4;
                }
                if dist(&len).unwrap() >= target {
                    best = best.min(cost);
                }
                code += 1;
                if code >= 4u32.pow(m as u32) {
                    break 'outer;
                }
            }
            let mut x = LongestShortestPath::<DAG>::new(n, s, t);
            for &(a, b, l, c) in &es {
                x.add(a, b, l, c);
            }
            assert_eq!(x.init_dist(), Some(d0));
            assert_eq!(x.solve_by_target_length(target), best);
            let new_len = x.get_edges();
            assert!((0..m).all(|i| new_len[i] >= base[i]));
            assert_eq!((0..m).map(|i| (new_len[i] - base[i]) * es[i].3).sum::<i64>(), best);
            assert!(dist(&new_len).unwrap() >= target);
            solved += 1;
        }
        assert!(solved > 200, "{solved}");
    }

    #[test]
    fn longest_shortest_path_brute() {
        run_lsp::<false>();
        run_lsp::<true>();
    }

    #[test]
    fn min_cost_b_flow_brute() {
        let (mut feasible, mut infeasible) = (0, 0);
        for _ in 0..3000 {
            let n = 1 + rng(4) as usize;
            let m = rng(6) as usize;
            let mut g = MinCostBFlow::new(n);
            let mut es = Vec::new();
            for _ in 0..m {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let lo = rnd(-3, 3);
                let hi = lo + rnd(0, 4);
                let cost = rnd(-5, 6);
                g.add(a, b, lo, hi, cost);
                es.push((a, b, lo, hi, cost));
            }
            let mut b = vec![0i64; n];
            for _ in 0..rng(4) {
                let (v, x) = (rng(n as u64) as usize, rnd(0, 4));
                if rng(2) == 0 {
                    g.add_source(v, x);
                    b[v] += x;
                } else {
                    g.add_sink(v, x);
                    b[v] -= x;
                }
            }
            // 全探索
            fn rec(
                i: usize,
                es: &[(usize, usize, i64, i64, i64)],
                bal: &mut Vec<i64>,
                cost: i64,
                best: &mut Option<i64>,
            ) {
                if i == es.len() {
                    if bal.iter().all(|&x| x == 0) {
                        *best = Some(best.map_or(cost, |b| b.min(cost)));
                    }
                    return;
                }
                let (a, b, lo, hi, c) = es[i];
                for f in lo..=hi {
                    bal[a] -= f;
                    bal[b] += f;
                    rec(i + 1, es, bal, cost + f * c, best);
                    bal[a] += f;
                    bal[b] -= f;
                }
            }
            let mut best = None;
            rec(0, &es, &mut b.clone(), 0, &mut best);
            let ans = g.solve();
            assert_eq!(ans, best.map(|x| x as i128));
            if ans.is_none() {
                infeasible += 1;
                continue;
            }
            feasible += 1;
            let mut bal = b.clone();
            let mut cost = 0;
            for (e, &(a, bb, lo, hi, c)) in g.get_edges().iter().zip(&es) {
                assert_eq!((e.frm, e.to, e.lower, e.upper, e.cost), (a, bb, lo, hi, c));
                assert!(lo <= e.flow && e.flow <= hi);
                bal[a] -= e.flow;
                bal[bb] += e.flow;
                cost += e.flow * c;
            }
            assert!(bal.iter().all(|&x| x == 0));
            assert_eq!(cost as i128, ans.unwrap());
            // ポテンシャル: 残りのある辺で p[to] <= p[frm] + cost
            let p = g.get_potential();
            for e in g.get_edges() {
                if e.flow < e.upper {
                    assert!(p[e.to] <= p[e.frm] + e.cost);
                }
                if e.flow > e.lower {
                    assert!(p[e.frm] <= p[e.to] - e.cost);
                }
            }
        }
        assert!(feasible > 300 && infeasible > 300);
    }

    #[test]
    fn dual_mcf_brute() {
        let mut solved = 0;
        for _ in 0..2000 {
            let n = 1 + rng(3) as usize;
            let mut b = vec![0i64; n];
            for _ in 0..rng(3) {
                let (u, v, x) = (rng(n as u64) as usize, rng(n as u64) as usize, rnd(0, 3));
                b[u] += x;
                b[v] -= x;
            }
            let es: Vec<(usize, usize, i64, i64)> = (0..rng(5))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rnd(-3, 4), rnd(0, 4)))
                .collect();
            let eval = |p: &[i64]| -> i64 {
                (0..n).map(|v| b[v] * p[v]).sum::<i64>()
                    + es.iter().map(|&(u, v, w, c)| c * (p[v] - p[u] - w).max(0)).sum::<i64>()
            };
            let mut d = DualMcf::new(n);
            for v in 0..n {
                d.add_b(v, b[v]);
            }
            for &(u, v, w, c) in &es {
                d.add_c(u, v, w, c);
            }
            let Some((val, p)) = d.solve() else { continue };
            solved += 1;
            assert_eq!(eval(&p) as i128, val);
            // p[0] = 0 に固定して、差が小さい範囲を全探索
            let r = 10i64;
            let mut best = i64::MAX;
            let mut q = vec![0i64; n];
            let total = (2 * r + 1).pow(n as u32 - 1);
            for code in 0..total {
                let mut c = code;
                for v in 1..n {
                    q[v] = c % (2 * r + 1) - r;
                    c /= 2 * r + 1;
                }
                best = best.min(eval(&q));
            }
            assert_eq!(best as i128, val);
        }
        assert!(solved > 300);
    }

    #[test]
    fn dual_mcf_constraint_brute() {
        let mut solved = 0;
        for _ in 0..2000 {
            let n = 1 + rng(3) as usize;
            let mut b = vec![0i64; n];
            for _ in 0..rng(3) {
                let (u, v, x) = (rng(n as u64) as usize, rng(n as u64) as usize, rnd(0, 30));
                b[u] += x;
                b[v] -= x;
            }
            let es: Vec<(usize, usize, i64, i64)> = (0..rng(4))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rnd(-3, 4), rnd(0, 4)))
                .collect();
            let cs: Vec<(usize, usize, i64)> = (0..rng(4))
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rnd(-3, 4)))
                .collect();
            let ok = |p: &[i64]| cs.iter().all(|&(u, v, w)| p[v] - p[u] <= w);
            let eval = |p: &[i64]| -> i64 {
                (0..n).map(|v| b[v] * p[v]).sum::<i64>()
                    + es.iter().map(|&(u, v, w, c)| c * (p[v] - p[u] - w).max(0)).sum::<i64>()
            };
            let mut d = DualMcf::new(n);
            for v in 0..n {
                d.add_b(v, b[v]);
            }
            for &(u, v, w, c) in &es {
                d.add_c(u, v, w, c);
            }
            for &(u, v, w) in &cs {
                d.add_constraint(u, v, w);
            }
            let res = d.solve();
            let r = 10i64;
            let mut best = None;
            let mut q = vec![0i64; n];
            let total = (2 * r + 1).pow(n as u32 - 1);
            for code in 0..total {
                let mut c = code;
                for v in 1..n {
                    q[v] = c % (2 * r + 1) - r;
                    c /= 2 * r + 1;
                }
                if ok(&q) {
                    best = Some(best.map_or(eval(&q), |x: i64| x.min(eval(&q))));
                }
            }
            match res {
                Some((val, p)) => {
                    solved += 1;
                    assert!(ok(&p));
                    assert_eq!(eval(&p) as i128, val);
                    assert_eq!(best.map(|x| x as i128), Some(val));
                }
                // 制約が矛盾していれば、範囲内にも満たす p は無い
                None => {
                    if best.is_none() {
                        continue;
                    }
                }
            }
        }
        assert!(solved > 300);
    }

    #[test]
    fn dual_mcf_constraint_beats_old_penalty() {
        // 制約を破る得が 2^30 を超えても、制約は守られる
        let big = 1i64 << 40;
        let mut d = DualMcf::new(2);
        d.add_b(1, -big);
        d.add_b(0, big);
        d.add_constraint(0, 1, 3);
        let (val, p) = d.solve().unwrap();
        assert_eq!((val, p[1] - p[0]), (-3 * big as i128, 3));
    }

    #[test]
    fn dual_mcf_contradicting_constraints() {
        let mut d = DualMcf::new(2);
        d.add_b(1, -1);
        d.add_b(0, 1);
        d.add_constraint(0, 1, -1);
        d.add_constraint(1, 0, 0);
        assert_eq!(d.solve(), None);
    }

    #[test]
    fn cyclic_b_flow_brute() {
        for _ in 0..3000 {
            let n = 1 + rng(6) as usize;
            let mut supply = vec![0i64; n];
            for _ in 0..rng(6) {
                let (u, v, x) = (rng(n as u64) as usize, rng(n as u64) as usize, rnd(0, 4));
                supply[u] += x;
                supply[v] -= x;
            }
            let cost: Vec<i64> = (0..n).map(|_| rnd(0, 6)).collect();
            let f = |mut x: i64| -> i64 {
                let mut res = x.abs() * cost[n - 1];
                for i in 0..n - 1 {
                    x += supply[i];
                    res += x.abs() * cost[i];
                }
                res
            };
            assert_eq!(cyclic_b_flow(&supply, &cost), (-40..=40).map(f).min().unwrap());
        }
        // 向きの確認: 0 から 1 へ 1 個、右回りは 1、左回りは 3 + 5
        assert_eq!(cyclic_b_flow(&[1, -1, 0], &[1, 3, 5]), 1);
        assert_eq!(cyclic_b_flow(&[1, -1, 0], &[10, 3, 5]), 8);
    }

    #[test]
    fn matching_on_line_vs_hungarian() {
        for _ in 0..2000 {
            let n = 1 + rng(5) as usize;
            let a: Vec<i64> = (0..n).map(|_| rnd(0, 3)).collect();
            let mut b: Vec<i64> = (0..n).map(|_| rnd(0, 3)).collect();
            while a.iter().sum::<i64>() > b.iter().sum::<i64>() {
                b[rng(n as u64) as usize] += 1;
            }
            let pos = |c: &[i64]| -> Vec<i64> {
                (0..n)
                    .flat_map(|i| std::iter::repeat_n(i as i64, c[i] as usize))
                    .collect()
            };
            let (pa, pb) = (pos(&a), pos(&b));
            let c: Vec<Vec<i64>> = pa
                .iter()
                .map(|&x| pb.iter().map(|&y| (x - y).abs()).collect())
                .collect();
            assert_eq!(min_cost_matching_on_line(&a, &b), hungarian::<true>(&c).0);
        }
    }

    #[test]
    fn unbalanced_transportation_vs_acl() {
        for _ in 0..2000 {
            let k = 1 + rng(3) as usize;
            let n = rng(6) as usize;
            let mut supply: Vec<i64> = (0..k).map(|_| rnd(0, 4)).collect();
            while supply.iter().sum::<i64>() < n as i64 {
                supply[rng(k as u64) as usize] += 1;
            }
            let mut x = UnbalancedTransportation::new(k, n, &supply);
            let mut g = MinCostFlowGraph::<i64>::new(k + n + 2);
            let (s, t) = (k + n, k + n + 1);
            for a in 0..k {
                g.add_edge(s, a, supply[a], 0);
            }
            for b in 0..n {
                g.add_edge(k + b, t, 1, 0);
            }
            for a in 0..k {
                for b in 0..n {
                    if rng(3) != 0 {
                        let c = rnd(0, 20);
                        x.add(a, b, c);
                        g.add_edge(a, k + b, 1, c);
                    }
                }
            }
            let sl = g.slope(s, t, n as i64);
            let mut want = vec![0i64];
            for w in sl.windows(2) {
                let ((f0, c0), (f1, c1)) = (w[0], w[1]);
                for f in f0 + 1..=f1 {
                    want.push(c0 + (c1 - c0) / (f1 - f0) * (f - f0));
                }
            }
            assert_eq!(x.calc(), want);
        }
    }
}
