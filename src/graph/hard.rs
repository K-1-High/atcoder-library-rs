//! 移植元: https://maspypy.github.io/library/graph/steiner_tree.hpp
//!         https://maspypy.github.io/library/graph/minimum_hamiltonian_cycle.hpp
//!         https://maspypy.github.io/library/graph/chromatic.hpp
//!         https://maspypy.github.io/library/graph/maximum_matching.hpp
//!         https://maspypy.github.io/library/graph/maximum_matching_size.hpp
//!         https://maspypy.github.io/library/graph/shortest_path/K_shortest_path.hpp
//!         https://maspypy.github.io/library/graph/tree_dp/subtree_depth_sum.hpp
//!         https://maspypy.github.io/library/graph/reachability.hpp

use crate::graph::base::Graph;
use crate::graph::tree::Tree;
use crate::graph::tree_dp::RerootingDp;
use crate::modint::modint61::ModInt61;
use crate::nt::prime::is_prime;
use crate::poly::fps::multipoint_interpolate;
use crate::random::{rng, rng_64};
use crate::setfunc::sps::power_projection_of_sps;
use ac_library::{Modulus, StaticModInt};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// region: SteinerTree requires=Graph
/// 指定した頂点(ターミナル)をすべてつなぐ、重み最小の木(Steiner 木)。
/// 辺の重みは `e.cost`、頂点の重みは `v_wt`(なければ 0)。返り値は (重み, 使う頂点, 使う辺の id)。
/// ターミナルの数を k として $O(3^k n + 2^k (n + m) \log n)$。
pub fn steiner_tree(g: &Graph<i64, false>, terminals: &[usize], v_wt: Option<&[i64]>) -> (i64, Vec<usize>, Vec<usize>) {
    const INF: i64 = 1 << 60;
    const NONE: u32 = u32::MAX;
    assert!(!terminals.is_empty());
    let (n, m, k) = (g.n(), g.m(), terminals.len());
    let zero = vec![0i64; n];
    let wt = v_wt.unwrap_or(&zero);
    // dp[s][v] = ターミナルの部分集合 s と頂点 v を含む木の最小重み
    let mut dp = vec![INF; n << k];
    dp[..n].copy_from_slice(wt);
    // par: 偶数 2t は「s を t と s - t に分けた」、奇数 2e + 1 は「辺 e を伸ばした」
    let mut par = vec![NONE; n << k];
    for s in 1..1usize << k {
        let (lo, hi) = dp.split_at_mut(s * n);
        let cur = &mut hi[..n];
        for (b, &v) in terminals.iter().enumerate() {
            if s & (1 << b) != 0 {
                cur[v] = cur[v].min(lo[(s ^ 1 << b) * n + v]);
            }
        }
        let mut t = s & (s - 1);
        while t > 0 {
            for v in 0..n {
                let c = lo[t * n + v] + lo[(s ^ t) * n + v] - wt[v];
                if c < cur[v] {
                    cur[v] = c;
                    par[s * n + v] = 2 * t as u32;
                }
            }
            t = (t - 1) & s;
        }
        // 根を動かす(Dijkstra)
        let mut que: BinaryHeap<Reverse<(i64, usize)>> =
            (0..n).filter(|&v| cur[v] < INF).map(|v| Reverse((cur[v], v))).collect();
        while let Some(Reverse((dv, v))) = que.pop() {
            if dv != cur[v] {
                continue;
            }
            for e in &g[v] {
                let c = dv + e.cost + wt[e.to];
                if c < cur[e.to] {
                    cur[e.to] = c;
                    par[s * n + e.to] = 2 * e.id as u32 + 1;
                    que.push(Reverse((c, e.to)));
                }
            }
        }
    }
    // 復元
    let (mut used_v, mut used_e) = (vec![false; n], vec![false; m]);
    let mut v_to_k = vec![usize::MAX; n];
    terminals.iter().enumerate().for_each(|(b, &v)| v_to_k[v] = b);
    let full = (1usize << k) - 1;
    let root = (0..n).min_by_key(|&v| dp[full * n + v]).unwrap();
    used_v[root] = true;
    let mut st = vec![(full, root)];
    while let Some((s, v)) = st.pop() {
        if s == 0 {
            continue;
        }
        let p = par[s * n + v];
        if p == NONE {
            st.push((s ^ 1 << v_to_k[v], v));
        } else if p & 1 == 1 {
            let eid = (p / 2) as usize;
            let e = g.edges()[eid];
            let w = v ^ e.frm ^ e.to;
            used_v[w] = true;
            used_e[eid] = true;
            st.push((s, w));
        } else {
            let t = (p / 2) as usize;
            st.push((t, v));
            st.push((s ^ t, v));
        }
    }
    let vs: Vec<usize> = (0..n).filter(|&v| used_v[v]).collect();
    let es: Vec<usize> = (0..m).filter(|&e| used_e[e]).collect();
    let cost = vs.iter().map(|&v| wt[v]).sum::<i64>() + es.iter().map(|&e| g.edges()[e].cost).sum::<i64>();
    (cost, vs, es)
}
// endregion

// region: MinimumHamiltonianCycle requires=Graph
/// 全頂点をちょうど1回ずつ通る閉路のうち、重みが最小のもの。(重み, 頂点の並び)。なければ `None`。
/// 最後の頂点 n - 1 から始めて戻る bit DP。$O(n^2 2^n)$。
pub fn minimum_hamiltonian_cycle<const D: bool>(g: &Graph<i64, D>) -> Option<(i64, Vec<usize>)> {
    const INF: i64 = 1 << 60;
    let n0 = g.n();
    // 頂点がないと始点 n0 - 1 が取れない。閉路は存在しないとする
    if n0 == 0 {
        return None;
    }
    let mut dist = vec![vec![INF; n0]; n0];
    for v in 0..n0 {
        for e in &g[v] {
            dist[v][e.to] = dist[v][e.to].min(e.cost);
        }
    }
    let n = n0 - 1;
    let full = (1usize << n) - 1;
    let mut dp = vec![INF; n << n];
    for v in 0..n {
        dp[(1 << v) * n + v] = dist[n][v];
    }
    for s in 0..1usize << n {
        for frm in 0..n {
            let d = dp[s * n + frm];
            if d >= INF {
                continue;
            }
            let mut rest = full & !s;
            while rest != 0 {
                let to = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                if dist[frm][to] < INF {
                    let t = s | 1 << to;
                    dp[t * n + to] = dp[t * n + to].min(d + dist[frm][to]);
                }
            }
        }
    }
    let best = (0..n)
        .filter(|&v| dist[v][n] < INF && dp[full * n + v] < INF)
        .min_by_key(|&v| dp[full * n + v] + dist[v][n])?;
    let res = dp[full * n + best] + dist[best][n];
    let mut cyc = vec![n, best];
    let mut t = full;
    while cyc.len() <= n {
        let to = *cyc.last().unwrap();
        let s = t ^ (1 << to);
        // 最後の1つは始点 n から来る
        let frm = (0..n)
            .find(|&f| dp[s * n + f] < INF && dist[f][to] < INF && dp[s * n + f] + dist[f][to] == dp[t * n + to])
            .unwrap();
        cyc.push(frm);
        t = s;
    }
    cyc.reverse();
    Some((res, cyc))
}
// endregion

// region: Chromatic requires=Graph,IsPrime,Rng,Sps,Fps
/// 彩色数(隣り合う頂点が違う色になるように塗るのに要る最小の色数)。$O(n 2^n)$。
///
/// 独立集合の数 I(s) について Σ_s (-1)^{n - |s|} I(s)^k が 0 でなければ k 色で塗れる、を k = 1, 2, ... と試す。
/// 和は 64 bit であふれさせたまま計算するので、たまたま 0 になると大きめの答えを返す。`trial` 回、乱数の素数を法にして
/// 同じ計算をし、最小を取る(どれも「塗れる」ことの証拠なので、小さい方が正しい)。
pub fn chromatic_number<T: Copy>(g: &Graph<T, false>, trial: usize) -> usize {
    let n = g.n();
    if n == 0 {
        return 0;
    }
    let mut nbd = vec![0usize; n];
    for e in g.edges() {
        nbd[e.frm] |= 1 << e.to;
        nbd[e.to] |= 1 << e.frm;
    }
    // dp[s] = s の部分集合である独立集合の数
    let mut dp = vec![0i64; 1 << n];
    dp[0] = 1;
    for v in 0..n {
        for s in 0..1usize << v {
            dp[s | 1 << v] = dp[s] + dp[s & !nbd[v]];
        }
    }
    let mut pw = vec![0i64; 1 << n];
    let mut solve = |p: i64| -> usize {
        for s in 0..1usize << n {
            pw[s] = if (n - s.count_ones() as usize) & 1 == 1 { -1 } else { 1 };
        }
        for k in 1..n {
            let mut sum = 0i64;
            for s in 0..1usize << n {
                pw[s] = if p == 0 {
                    pw[s].wrapping_mul(dp[s])
                } else {
                    pw[s] * (dp[s] % p) % p
                };
                sum = sum.wrapping_add(pw[s]);
            }
            if (if p == 0 { sum } else { sum % p }) != 0 {
                return k;
            }
        }
        n
    };
    let mut ans = solve(0);
    for _ in 0..trial {
        let p = loop {
            let p = (1 << 30) + rng(1 << 30);
            if is_prime(p as usize) {
                break p as i64;
            }
        };
        ans = ans.min(solve(p));
    }
    ans
}

/// 彩色多項式 P(x)(x 色でのうまい塗り方の数)の係数。n + 1 個、低次から。K は n + 1 以上の定数。$O(n^2 2^n)$。
pub fn chromatic_polynomial<M: Modulus, T: Copy, const K: usize>(g: &Graph<T, false>) -> Vec<StaticModInt<M>> {
    let n = g.n();
    let mut ng = vec![false; 1 << n];
    for e in g.edges() {
        ng[1 << e.frm | 1 << e.to] = true;
    }
    for s in 0..1usize << n {
        if ng[s] {
            for i in 0..n {
                ng[s | 1 << i] = true;
            }
        }
    }
    // f = 独立集合の指示関数。f^k の全体集合の係数が「k 色で塗る方法の数」
    let one = StaticModInt::<M>::new(1);
    let f: Vec<StaticModInt<M>> = ng.iter().map(|&b| StaticModInt::<M>::new(!b as u32)).collect();
    let mut wt = vec![StaticModInt::<M>::new(0); 1 << n];
    wt[(1 << n) - 1] = one;
    let ys = power_projection_of_sps::<StaticModInt<M>, K>(&wt, &f, n + 1, one);
    let xs: Vec<StaticModInt<M>> = (0..=n).map(StaticModInt::<M>::new).collect();
    multipoint_interpolate(&xs, &ys)
}
// endregion

// region: MaximumMatching requires=Graph
/// 一般グラフの最大マッチング。(大きさ, 各頂点の相手)。$O(n^3)$。
/// 「組合せ最適化」第2版、アルゴリズム 10.2(花を縮約しながら増加道を探す)。
pub fn maximum_matching<T: Copy>(g: &Graph<T, false>) -> (usize, Vec<Option<usize>>) {
    let n = g.n();
    let mut mu: Vec<usize> = (0..n).collect();
    let (mut phi, mut rho) = (mu.clone(), mu.clone());
    let mut ans = 0;
    for e in g.edges() {
        if e.frm != e.to && mu[e.frm] == e.frm && mu[e.to] == e.to {
            mu[e.frm] = e.to;
            mu[e.to] = e.frm;
            ans += 1;
        }
    }
    fn odd(mu: &[usize], phi: &[usize], x: usize) -> bool {
        mu[x] != x && phi[mu[x]] == mu[x]
    }
    fn out_of_forest(mu: &[usize], phi: &[usize], x: usize) -> bool {
        mu[x] != x && phi[mu[x]] == mu[x] && phi[x] == x
    }
    // x から、交互木の根までの道
    fn path(mu: &[usize], phi: &[usize], mut x: usize) -> Vec<usize> {
        let mut p = vec![x];
        while mu[x] != x {
            p.push(mu[x]);
            p.push(phi[mu[x]]);
            x = phi[mu[x]];
        }
        p
    }
    let mut on_path = vec![false; n];
    let mut scanned = vec![false; n];
    loop {
        for v in 0..n {
            phi[v] = v;
            rho[v] = v;
            scanned[v] = false;
        }
        let mut aug = false;
        loop {
            let mut upd = false;
            for x in 0..n {
                if upd {
                    break;
                }
                if scanned[x] || odd(&mu, &phi, x) {
                    continue;
                }
                for e in &g[x] {
                    let y = e.to;
                    if out_of_forest(&mu, &phi, y) {
                        // 木を伸ばす
                        upd = true;
                        phi[y] = x;
                    } else if rho[y] != rho[x] && !odd(&mu, &phi, y) {
                        upd = true;
                        let (mut px, mut py) = (path(&mu, &phi, x), path(&mu, &phi, y));
                        if px.last() != py.last() {
                            // 別の木どうし: 増加道
                            aug = true;
                            for p in [&px, &py] {
                                for i in (1..p.len()).step_by(2) {
                                    let v = p[i];
                                    mu[phi[v]] = v;
                                    mu[v] = phi[v];
                                }
                            }
                            mu[x] = y;
                            mu[y] = x;
                            ans += 1;
                            break;
                        }
                        // 同じ木: 花を縮約する。r は2つの道が合流する最初の(縮約後の)頂点
                        let (nx, ny) = (px.len(), py.len());
                        let mut r = usize::MAX;
                        for i in (0..nx).step_by(2) {
                            let v = px[i];
                            let j = i as isize + ny as isize - nx as isize;
                            if 0 <= j && (j as usize) < ny && py[j as usize] == v && rho[v] == v {
                                r = v;
                                break;
                            }
                        }
                        while *px.last().unwrap() != r {
                            px.pop();
                        }
                        while *py.last().unwrap() != r {
                            py.pop();
                        }
                        let mut change = Vec::new();
                        for p in [&py, &px] {
                            for i in (1..p.len()).step_by(2) {
                                let v = p[i];
                                if rho[phi[v]] != r {
                                    change.push(v);
                                }
                            }
                        }
                        for &v in &change {
                            let w = phi[v];
                            phi[w] = v;
                        }
                        if rho[x] != r {
                            phi[x] = y;
                        }
                        if rho[y] != r {
                            phi[y] = x;
                        }
                        px.iter().chain(&py).for_each(|&v| on_path[v] = true);
                        for v in 0..n {
                            if on_path[rho[v]] {
                                rho[v] = r;
                            }
                        }
                        on_path.fill(false);
                    }
                }
                scanned[x] = true;
            }
            if !upd || aug {
                break;
            }
        }
        if !aug {
            break;
        }
    }
    (ans, (0..n).map(|v| Some(mu[v]).filter(|&w| w != v)).collect())
}
// endregion

// region: MaximumMatchingSize requires=Graph,ModInt61,Rng
/// 一般グラフの最大マッチングの大きさだけを、乱数を入れた Tutte 行列の階数の半分として求める。$O(n^3)$。
/// 誤る確率は n / 2^61 程度。相手も要るなら `maximum_matching`。
pub fn maximum_matching_size<T: Copy>(g: &Graph<T, false>) -> usize {
    let n = g.n();
    let zero = ModInt61::new(0);
    let mut a = vec![vec![zero; n]; n];
    for e in g.edges() {
        let x = ModInt61::new(rng_64() % ((1 << 61) - 1));
        a[e.frm][e.to] += x;
        a[e.to][e.frm] -= x;
    }
    // 掃き出し法で階数
    let mut rank = 0;
    for col in 0..n {
        let Some(piv) = (rank..n).find(|&i| a[i][col] != zero) else {
            continue;
        };
        a.swap(rank, piv);
        let inv = ModInt61::new(1) / a[rank][col];
        for i in rank + 1..n {
            if a[i][col] == zero {
                continue;
            }
            let c = a[i][col] * inv;
            for j in col..n {
                let t = a[rank][j] * c;
                a[i][j] -= t;
            }
        }
        rank += 1;
    }
    rank / 2
}
// endregion

// region: KShortestPath requires=Graph
/// s から t への単純な道(同じ頂点を2回通らない)を、重みの小さい順に k 本まで。各要素は (重み, 頂点列, 辺 id 列)。
/// 見つけた道の途中から分岐する道を、辺と頂点を禁止した Dijkstra で探す(Yen の方法)。
pub fn k_shortest_path(g: &Graph<i64, true>, s: usize, t: usize, k: usize) -> Vec<(i64, Vec<usize>, Vec<usize>)> {
    const INF: i64 = 1 << 60;
    const NONE: usize = usize::MAX;
    let n = g.n();
    let mut res: Vec<(i64, Vec<usize>, Vec<usize>)> = Vec::new();
    // 探索の起点: (固定する辺の列, 使ってはいけない辺)
    let mut nodes: Vec<(Vec<usize>, Vec<usize>)> = vec![(Vec::new(), Vec::new())];
    // 答えの候補: (重み, 辺の列, 禁止した辺, 固定した辺の数)
    let mut paths: Vec<(i64, Vec<usize>, Vec<usize>, usize)> = Vec::new();
    let mut dist = vec![INF; n];
    let (mut ng_v, mut ng_e) = (vec![false; n], vec![false; g.m()]);
    let mut par = vec![NONE; n];
    while res.len() < k {
        for (es, ng_es) in nodes.drain(..) {
            par.fill(NONE);
            ng_v.fill(false);
            ng_e.fill(false);
            dist.fill(INF);
            let pref_cost: i64 = es.iter().map(|&x| g.edges()[x].cost).sum();
            for &x in &es {
                ng_v[g.edges()[x].frm] = true;
                ng_e[x] = true;
            }
            ng_es.iter().for_each(|&x| ng_e[x] = true);
            let s0 = es.last().map_or(s, |&x| g.edges()[x].to);
            let mut que = BinaryHeap::new();
            dist[s0] = pref_cost;
            que.push(Reverse((pref_cost, s0)));
            while let Some(Reverse((dv, v))) = que.pop() {
                if dv != dist[v] {
                    continue;
                }
                if v == t {
                    break;
                }
                for e in &g[v] {
                    if ng_e[e.id] || ng_v[e.to] {
                        continue;
                    }
                    if dv + e.cost < dist[e.to] {
                        dist[e.to] = dv + e.cost;
                        par[e.to] = e.id;
                        que.push(Reverse((dist[e.to], e.to)));
                    }
                }
            }
            if dist[t] >= INF || (s0 != t && par[t] == NONE) {
                continue;
            }
            let mut add_e = Vec::new();
            let mut v = t;
            while v != s0 {
                add_e.push(par[v]);
                v = g.edges()[par[v]].frm;
            }
            add_e.reverse();
            let fixed = es.len();
            let mut es = es;
            es.extend(add_e);
            paths.push((dist[t], es, ng_es, fixed));
        }
        let Some(idx) = (0..paths.len()).min_by_key(|&i| paths[i].0) else {
            break;
        };
        let (cost, es, ng_es, fixed) = paths.swap_remove(idx);
        let mut vs = vec![s];
        vs.extend(es.iter().map(|&x| g.edges()[x].to));
        // この道の fixed 本目以降のどこかで分岐する道を、次の候補にする
        for i in fixed..es.len() {
            let mut new_ng = ng_es.clone();
            new_ng.push(es[i]);
            nodes.push((es[..i].to_vec(), new_ng));
        }
        res.push((cost, vs, es));
    }
    res
}
// endregion

// region: SubtreeDepthSum requires=RerootingDp
/// 木の各頂点 v について、v を根としたときの「全頂点までの距離の和」。部分木に限った値も引ける。
pub struct SubtreeDepthSum {
    dp: RerootingDp<(usize, i64)>,
}

impl SubtreeDepthSum {
    pub fn new(tree: &Tree<i64>) -> Self {
        let dp = RerootingDp::new(
            tree,
            |a: &(usize, i64), b: &(usize, i64)| (a.0 + b.0, a.1 + b.1),
            |a, _| (a.0 + 1, a.1),
            |a, r, nxt| {
                (
                    a.0,
                    a.1 + a.0 as i64 * (tree.depth_weighted[r] - tree.depth_weighted[nxt]).abs(),
                )
            },
            (0, 0),
        );
        Self { dp }
    }

    /// v を根としたときの (頂点数, v からの距離の和)。
    pub fn get(&self, v: usize) -> (usize, i64) {
        self.dp.dp[v]
    }

    /// root を根としたときの、v の部分木についての (頂点数, v からの距離の和)。`tree` は `new` に渡したもの。
    pub fn get_subtree(&self, tree: &Tree<i64>, v: usize, root: usize) -> (usize, i64) {
        self.dp.get(tree, v, root)
    }
}
// endregion

// region: Reachability requires=Graph
/// 有向グラフで「a から b へ行けるか」のクエリにまとめて答える。$O((N + M) Q / 64)$。
/// 強連結成分に分けたあと、始点を 64 個ずつまとめてビット並列で DAG の上を流す。
pub fn reachability<T: Copy>(g: &Graph<T, true>, query: &[(usize, usize)]) -> Vec<bool> {
    let n = g.n();
    let mut scc = ac_library::SccGraph::new(n);
    g.edges().iter().for_each(|e| scc.add_edge(e.frm, e.to));
    let groups = scc.scc();
    let c = groups.len();
    let mut comp = vec![0; n];
    for (i, grp) in groups.iter().enumerate() {
        grp.iter().for_each(|&v| comp[v] = i);
    }
    // 成分の番号はトポロジカル順(辺は小さい方から大きい方へ)
    let mut edges: Vec<(usize, usize)> = g
        .edges()
        .iter()
        .map(|e| (comp[e.frm], comp[e.to]))
        .filter(|&(a, b)| a < b)
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let q = query.len();
    let mut ans = vec![false; q];
    let mut starts = Vec::new();
    let mut qid: Vec<Vec<usize>> = vec![Vec::new(); c];
    for (i, &(a, b)) in query.iter().enumerate() {
        let (a, b) = (comp[a], comp[b]);
        if a >= b {
            ans[i] = a == b;
            continue;
        }
        qid[a].push(i);
        starts.push(a);
    }
    starts.sort_unstable();
    starts.dedup();
    let mut dp = vec![0u64; c];
    let mut p = 0;
    for chunk in starts.chunks(64) {
        dp[chunk[0]..].fill(0);
        for (i, &s) in chunk.iter().enumerate() {
            dp[s] |= 1 << i;
        }
        while p < edges.len() && edges[p].0 < chunk[0] {
            p += 1;
        }
        for &(a, b) in &edges[p..] {
            dp[b] |= dp[a];
        }
        for (i, &s) in chunk.iter().enumerate() {
            for &id in &qid[s] {
                ans[id] = dp[comp[query[id].1]] & (1 << i) != 0;
            }
        }
    }
    ans
}

/// ans[v] = v から行ける頂点の数(v 自身を含む)。$O(N (N + M) / 128)$。
/// 頂点を 128 個ずつまとめ、逆向きの DAG に流して数える。
/// https://codeforces.com/contest/2041/problem/K
pub fn count_reachable<T: Copy>(g: &Graph<T, true>) -> Vec<usize> {
    let n = g.n();
    let mut scc = ac_library::SccGraph::new(n);
    g.edges().iter().for_each(|e| scc.add_edge(e.to, e.frm));
    let groups = scc.scc();
    let nc = groups.len();
    let mut comp = vec![0; n];
    for (i, grp) in groups.iter().enumerate() {
        grp.iter().for_each(|&v| comp[v] = i);
    }
    let mut sz: Vec<usize> = groups.iter().map(|grp| grp.len()).collect();
    let mut edges: Vec<(usize, usize)> = g
        .edges()
        .iter()
        .map(|e| (comp[e.to], comp[e.frm]))
        .filter(|&(a, b)| a != b)
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let mut ans = vec![0usize; nc];
    let mut dp = vec![0u128; nc];
    let (mut p, mut idx) = (0, 0);
    while p < nc {
        let s = p;
        dp[s..].fill(0);
        // 1 つの成分が 128 個を超えるときは、次の回に残りを回す
        let mut k = 0;
        while k < 128 && p < nc {
            if sz[p] == 0 {
                p += 1;
                continue;
            }
            let m = sz[p].min(128 - k);
            // m は 1..=128 なので、下位 m ビットの 1 は MAX >> (128 - m) で作れる(m = 128 でも桁あふれしない)
            dp[p] |= (u128::MAX >> (128 - m)) << k;
            sz[p] -= m;
            k += m;
        }
        while idx < edges.len() && edges[idx].0 < s {
            idx += 1;
        }
        for &(a, b) in &edges[idx..] {
            dp[b] |= dp[a];
        }
        for v in s..nc {
            ans[v] += dp[v].count_ones() as usize;
        }
    }
    comp.iter().map(|&c| ans[c]).collect()
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hamiltonian_cycle_empty_graph() {
        assert_eq!(minimum_hamiltonian_cycle(&Graph::<i64, true>::new(0)), None);
    }


    const INF: i64 = 1 << 60;

    #[test]
    fn count_reachable_brute() {
        for it in 0..120 {
            // 頂点が 128 を超える場合と、128 を超える強連結成分がある場合を混ぜる
            let n = if it % 3 == 0 {
                1 + rng(12) as usize
            } else {
                100 + rng(250) as usize
            };
            let m = rng(2 * n as u64 + 1) as usize;
            let mut g = Graph::<i64, true>::new(n);
            for _ in 0..m {
                g.add(rng(n as u64) as usize, rng(n as u64) as usize, 1);
            }
            if it % 3 == 2 {
                let k = 130 + rng(60) as usize;
                (0..k.min(n)).for_each(|i| g.add(i, (i + 1) % k.min(n), 1));
            }
            g.build();
            let got = count_reachable(&g);
            for s in 0..n {
                let mut seen = vec![false; n];
                seen[s] = true;
                let mut st = vec![s];
                while let Some(v) = st.pop() {
                    for e in &g[v] {
                        if !seen[e.to] {
                            seen[e.to] = true;
                            st.push(e.to);
                        }
                    }
                }
                assert_eq!(got[s], seen.iter().filter(|&&b| b).count(), "n={n} s={s}");
            }
        }
    }

    fn random_graph<const D: bool>(n: usize, m: usize, wmax: u64) -> Graph<i64, D> {
        let mut g = Graph::<i64, D>::new(n);
        for _ in 0..m {
            let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
            if a != b {
                g.add(a, b, 1 + rng(wmax) as i64);
            }
        }
        g.build();
        g
    }

    #[test]
    fn steiner() {
        for _ in 0..300 {
            let n = 1 + rng(7) as usize;
            let g = random_graph::<false>(n, rng(12) as usize, 9);
            let wt: Vec<i64> = (0..n).map(|_| rng(5) as i64).collect();
            let use_wt = rng(2) == 0;
            let mut ts: Vec<usize> = (0..n).filter(|_| rng(2) == 0).collect();
            if ts.is_empty() {
                ts.push(rng(n as u64) as usize);
            }
            // 頂点集合 u ⊇ ターミナル を決め、その中の最小全域木
            let mut best = INF;
            for u in 1..1usize << n {
                if ts.iter().any(|&t| u & (1 << t) == 0) {
                    continue;
                }
                let mut es: Vec<(i64, usize, usize)> = g
                    .edges()
                    .iter()
                    .filter(|e| u & (1 << e.frm) != 0 && u & (1 << e.to) != 0)
                    .map(|e| (e.cost, e.frm, e.to))
                    .collect();
                es.sort_unstable();
                let mut uf = ac_library::Dsu::new(n);
                let mut cost: i64 = if use_wt {
                    (0..n).filter(|&v| u & (1 << v) != 0).map(|v| wt[v]).sum()
                } else {
                    0
                };
                let mut cnt = 1;
                for (c, a, b) in es {
                    if !uf.same(a, b) {
                        uf.merge(a, b);
                        cost += c;
                        cnt += 1;
                    }
                }
                if cnt == u.count_ones() {
                    best = best.min(cost);
                }
            }
            if best >= INF {
                continue;
            }
            let (cost, vs, es) = steiner_tree(&g, &ts, use_wt.then_some(&wt[..]));
            assert_eq!(cost, best);
            assert!(ts.iter().all(|t| vs.contains(t)));
            assert_eq!(es.len() + 1, vs.len());
            let mut uf = ac_library::Dsu::new(n);
            es.iter().for_each(|&e| {
                uf.merge(g.edges()[e].frm, g.edges()[e].to);
            });
            assert!(vs.iter().all(|&v| uf.same(v, vs[0])));
        }
    }

    fn run_hamilton<const D: bool>() {
        for _ in 0..300 {
            let n = 2 + rng(5) as usize;
            let g = random_graph::<D>(n, rng(20) as usize, 9);
            let mut dist = vec![vec![INF; n]; n];
            for v in 0..n {
                for e in &g[v] {
                    dist[v][e.to] = dist[v][e.to].min(e.cost);
                }
            }
            let mut perm: Vec<usize> = (0..n - 1).collect();
            let mut best = INF;
            loop {
                let mut c = dist[n - 1][perm[0]].min(INF);
                for w in perm.windows(2) {
                    c = (c + dist[w[0]][w[1]]).min(INF);
                }
                c = (c + dist[perm[n - 2]][n - 1]).min(INF);
                best = best.min(c);
                let Some(i) = (0..n.saturating_sub(2)).rev().find(|&i| perm[i] < perm[i + 1]) else {
                    break;
                };
                let j = (i + 1..n - 1).rev().find(|&j| perm[j] > perm[i]).unwrap();
                perm.swap(i, j);
                perm[i + 1..].reverse();
            }
            match minimum_hamiltonian_cycle(&g) {
                None => assert!(best >= INF),
                Some((c, cyc)) => {
                    assert_eq!(c, best);
                    let mut s = cyc.clone();
                    s.sort_unstable();
                    assert_eq!(s, (0..n).collect::<Vec<_>>());
                    assert_eq!((0..n).map(|i| dist[cyc[i]][cyc[(i + 1) % n]]).sum::<i64>(), c);
                }
            }
        }
    }

    #[test]
    fn hamilton() {
        run_hamilton::<false>();
        run_hamilton::<true>();
    }

    #[test]
    fn chromatic() {
        use ac_library::{Mod998244353, ModInt998244353 as Mint};
        for _ in 0..200 {
            let n = 1 + rng(7) as usize;
            let g = random_graph::<false>(n, rng(14) as usize, 1);
            let adj = |a: usize, b: usize| g[a].iter().any(|e| e.to == b);
            // k 色での塗り方の数を全探索
            let count = |k: usize| -> u64 {
                let mut cnt = 0;
                let mut col = vec![0; n];
                'outer: loop {
                    if (0..n).all(|a| (0..a).all(|b| !adj(a, b) || col[a] != col[b])) {
                        cnt += 1;
                    }
                    let mut i = 0;
                    loop {
                        if i == n {
                            break 'outer;
                        }
                        col[i] += 1;
                        if col[i] < k {
                            break;
                        }
                        col[i] = 0;
                        i += 1;
                    }
                }
                if k == 0 { 0 } else { cnt }
            };
            let want = (1..=n).find(|&k| count(k) > 0).unwrap();
            assert_eq!(chromatic_number(&g, 0), want);
            assert_eq!(chromatic_number(&g, 2), want);
            let poly = chromatic_polynomial::<Mod998244353, i64, 8>(&g);
            assert_eq!(poly.len(), n + 1);
            for k in 0..=4usize.min(n) {
                let v = poly.iter().rev().fold(Mint::new(0), |acc, &c| acc * Mint::new(k) + c);
                assert_eq!(v, Mint::new(count(k)));
            }
        }
    }

    #[test]
    fn matching() {
        for _ in 0..1500 {
            let n = 1 + rng(10) as usize;
            let mut g = Graph::<i64, false>::new(n);
            for _ in 0..rng(16) {
                g.add(rng(n as u64) as usize, rng(n as u64) as usize, 0);
            }
            g.build();
            // bit DP: 残っている頂点集合での最大マッチング
            let mut dp = vec![0usize; 1 << n];
            for s in 1..1usize << n {
                let v = s.trailing_zeros() as usize;
                let rest = s & (s - 1);
                dp[s] = dp[rest];
                for e in &g[v] {
                    if e.to != v && rest & (1 << e.to) != 0 {
                        dp[s] = dp[s].max(dp[rest ^ 1 << e.to] + 1);
                    }
                }
            }
            let want = dp[(1 << n) - 1];
            let (size, mate) = maximum_matching(&g);
            assert_eq!(size, want);
            assert_eq!(mate.iter().flatten().count(), 2 * size);
            for v in 0..n {
                if let Some(w) = mate[v] {
                    assert!(mate[w] == Some(v) && w != v && g[v].iter().any(|e| e.to == w));
                }
            }
            assert_eq!(maximum_matching_size(&g), want);
        }
    }

    #[test]
    fn k_shortest() {
        for _ in 0..500 {
            let n = 2 + rng(5) as usize;
            let g = random_graph::<true>(n, rng(14) as usize, 5);
            let (s, t) = (rng(n as u64) as usize, rng(n as u64) as usize);
            // 単純な道を全部
            fn dfs(g: &Graph<i64, true>, v: usize, t: usize, seen: u32, cost: i64, out: &mut Vec<i64>) {
                if v == t {
                    out.push(cost);
                    return;
                }
                for e in &g[v] {
                    if seen & (1 << e.to) == 0 {
                        dfs(g, e.to, t, seen | 1 << e.to, cost + e.cost, out);
                    }
                }
            }
            let mut all = Vec::new();
            dfs(&g, s, t, 1 << s, 0, &mut all);
            all.sort_unstable();
            let k = 1 + rng(6) as usize;
            let got = k_shortest_path(&g, s, t, k);
            assert_eq!(
                got.iter().map(|x| x.0).collect::<Vec<_>>(),
                all.iter().copied().take(k).collect::<Vec<_>>(),
                "{} {}",
                s,
                t
            );
            let mut seen = Vec::new();
            for (cost, vs, es) in got {
                assert_eq!((vs[0], *vs.last().unwrap()), (s, t));
                assert_eq!(es.iter().map(|&e| g.edges()[e].cost).sum::<i64>(), cost);
                for (i, &e) in es.iter().enumerate() {
                    assert_eq!((g.edges()[e].frm, g.edges()[e].to), (vs[i], vs[i + 1]));
                }
                let mut d = vs.clone();
                d.sort_unstable();
                d.dedup();
                assert_eq!(d.len(), vs.len());
                assert!(!seen.contains(&es));
                seen.push(es);
            }
        }
    }

    #[test]
    fn depth_sum_and_reachability() {
        for _ in 0..200 {
            let n = 1 + rng(12) as usize;
            let mut g = Graph::<i64, false>::new(n);
            for v in 1..n {
                g.add(rng(v as u64) as usize, v, 1 + rng(5) as i64);
            }
            g.build();
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let ds = SubtreeDepthSum::new(&tree);
            for root in 0..n {
                let t2 = Tree::new(&g, root);
                assert_eq!(ds.get(root), (n, t2.depth_weighted.iter().sum::<i64>()));
                for v in 0..n {
                    let sub: Vec<usize> = (0..n).filter(|&u| t2.in_subtree(u, v)).collect();
                    let sum: i64 = sub.iter().map(|&u| t2.depth_weighted[u] - t2.depth_weighted[v]).sum();
                    assert_eq!(ds.get_subtree(&tree, v, root), (sub.len(), sum));
                }
            }

            let m = rng(20) as usize;
            let h = random_graph::<true>(n, m, 1);
            let mut reach = vec![vec![false; n]; n];
            for v in 0..n {
                reach[v][v] = true;
                for e in &h[v] {
                    reach[v][e.to] = true;
                }
            }
            for k in 0..n {
                for a in 0..n {
                    for b in 0..n {
                        reach[a][b] |= reach[a][k] && reach[k][b];
                    }
                }
            }
            let qs: Vec<(usize, usize)> = (0..n * n).map(|i| (i / n, i % n)).collect();
            let got = reachability(&h, &qs);
            for (i, &(a, b)) in qs.iter().enumerate() {
                assert_eq!(got[i], reach[a][b]);
            }
        }
        // 始点が 64 個を超える場合
        let n = 300;
        let mut g = Graph::<i64, true>::new(n);
        (0..n - 1).for_each(|v| g.add(v, v + 1, 0));
        g.build();
        let qs: Vec<(usize, usize)> = (0..n).map(|a| (a, (a * 7) % n)).collect();
        let got = reachability(&g, &qs);
        assert!(qs.iter().zip(&got).all(|(&(a, b), &r)| r == (a <= b)));
    }
}
