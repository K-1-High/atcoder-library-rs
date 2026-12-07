//! 移植元: https://maspypy.github.io/library/flow/k_ary_optimization.hpp
//!         https://maspypy.github.io/library/flow/incremental_maxflow.hpp

use ac_library::MfGraph;
use rustc_hash::FxHashMap;

// region: KAryOptimization
/// 変数 i が 0 以上 ks[i] 未満の値を取るときの、1変数・2変数の費用の和の最小化(`MINIMIZE = false` なら最大化)。
/// 2変数の費用は Monge(最大化なら符号を反転して Monge)であること。最小カットに直す。
pub struct KAryOptimization<const MINIMIZE: bool> {
    n: usize,
    ks: Vec<usize>,
    /// idx[i][j] がカットの始点側にある ⇔ 変数 i の値が j 以上。
    idx: Vec<Vec<usize>>,
    edges: FxHashMap<(usize, usize), i64>,
    source: usize,
    sink: usize,
    nxt: usize,
    base_cost: i64,
}

impl<const MINIMIZE: bool> KAryOptimization<MINIMIZE> {
    const INF: i64 = 1 << 60;

    pub fn new(ks: &[usize]) -> Self {
        let mut res = Self {
            n: ks.len(),
            ks: ks.to_vec(),
            idx: Vec::new(),
            edges: FxHashMap::default(),
            source: 0,
            sink: 1,
            nxt: 2,
            base_cost: 0,
        };
        for &k in ks {
            assert!(k >= 1);
            let mut ids = vec![0; k + 1];
            ids[k] = res.sink;
            for id in ids.iter_mut().take(k).skip(1) {
                *id = res.nxt;
                res.nxt += 1;
            }
            for j in 1..k.saturating_sub(1) {
                res.add_edge(ids[j + 1], ids[j], Self::INF);
            }
            res.idx.push(ids);
        }
        res
    }

    #[inline]
    fn sg(x: i64) -> i64 {
        if MINIMIZE { x } else { -x }
    }

    /// 変数 i を j にするときの費用 cost[j] を足す。
    pub fn add_1(&mut self, i: usize, cost: &[i64]) {
        assert!(i < self.n && cost.len() == self.ks[i]);
        self.add_1_inner(i, cost.iter().map(|&x| Self::sg(x)).collect());
    }

    /// 変数 i を a、変数 j を b にするときの費用 cost[a][b] を足す。
    pub fn add_2(&mut self, i: usize, j: usize, cost: &[Vec<i64>]) {
        assert!(i < self.n && j < self.n && i != j && cost.len() == self.ks[i]);
        assert!(cost.iter().all(|r| r.len() == self.ks[j]));
        let (h, w) = (self.ks[i], self.ks[j]);
        let mut cost: Vec<Vec<i64>> = cost.iter().map(|r| r.iter().map(|&x| Self::sg(x)).collect()).collect();
        self.add_1_inner(j, cost[0].clone());
        // 行 0 を全行から引く。a = 0 を最後にしないと、引く元の cost[0] が先に 0 になってしまう
        for a in (0..h).rev() {
            for b in 0..w {
                cost[a][b] -= cost[0][b];
            }
        }
        let tmp: Vec<i64> = (0..h).map(|a| cost[a][w - 1]).collect();
        self.add_1_inner(i, tmp.clone());
        for a in 0..h {
            for b in 0..w {
                cost[a][b] -= tmp[a];
            }
        }
        for a in 1..h {
            for b in 0..w - 1 {
                let x = cost[a][b] + cost[a - 1][b + 1] - cost[a - 1][b] - cost[a][b + 1];
                assert!(x >= 0, "Monge でない");
                self.add_edge(self.idx[i][a], self.idx[j][b + 1], x);
            }
        }
    }

    /// (最適値, 各変数の値)。
    pub fn calc(&self) -> (i64, Vec<usize>) {
        let mut g = MfGraph::<i64>::new(self.nxt);
        for (&(a, b), &cap) in &self.edges {
            g.add_edge(a, b, cap);
        }
        let val = g.flow(self.source, self.sink) + self.base_cost;
        let reach = g.min_cut(self.source);
        let ans = (0..self.n)
            .map(|i| (1..self.ks[i]).filter(|&j| reach[self.idx[i][j]]).count())
            .collect();
        (Self::sg(val), ans)
    }

    fn add_edge(&mut self, i: usize, j: usize, t: i64) {
        assert!(t >= 0);
        if t > 0 {
            let e = self.edges.entry((i, j)).or_insert(0);
            *e = (*e + t).min(Self::INF);
        }
    }

    fn add_1_inner(&mut self, i: usize, mut cost: Vec<i64>) {
        self.base_cost += cost[0];
        // cost[0] を全部から引く。j = 0 を最後にしないと、引く元が先に 0 になってしまう
        for j in (0..self.ks[i]).rev() {
            cost[j] -= cost[0];
        }
        for j in 1..self.ks[i] {
            // 値を j 以上にすると x かかる
            let x = cost[j] - cost[j - 1];
            if x > 0 {
                self.add_edge(self.idx[i][j], self.sink, x);
            }
            if x < 0 {
                self.base_cost += x;
                self.add_edge(self.source, self.idx[i][j], -x);
            }
        }
    }
}
// endregion

// region: IncrementalMaxFlow
/// 流したあとで辺を足せる最大流(Dinic)。足したあとの `flow` は、前回の流れの続きから増やす。
pub struct IncrementalMaxFlow {
    n: usize,
    source: usize,
    sink: usize,
    /// 残余グラフの辺 (行き先, 残り容量)。2i と 2i + 1 が互いの逆辺。
    edges: Vec<(u32, i64)>,
    init_cap: Vec<i64>,
    head: Vec<u32>,
    nxt: Vec<u32>,
    prog: Vec<u32>,
    level: Vec<i32>,
    calculated: bool,
    flow_ans: i64,
}

impl IncrementalMaxFlow {
    const NIL: u32 = !0;
    const INF: i64 = 1 << 60;

    pub fn new(n: usize, source: usize, sink: usize) -> Self {
        assert!(source < n && sink < n && source != sink);
        Self {
            n,
            source,
            sink,
            edges: Vec::new(),
            init_cap: Vec::new(),
            head: vec![Self::NIL; n],
            nxt: Vec::new(),
            prog: vec![Self::NIL; n],
            level: vec![-1; n],
            calculated: false,
            flow_ans: 0,
        }
    }

    /// 辺 frm → to(容量 cap)と、逆向き(容量 rev_cap)を足す。
    pub fn add(&mut self, frm: usize, to: usize, cap: i64, rev_cap: i64) {
        self.calculated = false;
        assert!(frm < self.n && to < self.n && 0 <= cap && 0 <= rev_cap);
        if frm == to {
            return;
        }
        self.nxt.push(self.head[frm]);
        self.head[frm] = self.nxt.len() as u32 - 1;
        self.edges.push((to as u32, cap));
        self.nxt.push(self.head[to]);
        self.head[to] = self.nxt.len() as u32 - 1;
        self.edges.push((frm as u32, rev_cap));
        self.init_cap.push(cap);
        self.init_cap.push(rev_cap);
    }

    fn bfs(&mut self, que: &mut [u32]) {
        self.level.fill(-1);
        let (mut ql, mut qr) = (0, 0);
        self.level[self.source] = 0;
        que[qr] = self.source as u32;
        qr += 1;
        while ql < qr {
            let v = que[ql] as usize;
            ql += 1;
            let mut i = self.head[v];
            while i != Self::NIL {
                let (to, cap) = self.edges[i as usize];
                let to = to as usize;
                if cap > 0 && self.level[to] == -1 {
                    self.level[to] = self.level[v] + 1;
                    que[qr] = to as u32;
                    qr += 1;
                    if to == self.sink {
                        return;
                    }
                }
                i = self.nxt[i as usize];
            }
        }
    }

    // sink 側から「v まで lim 流してくる」方式(ACL と同じ)
    fn dfs(&mut self, v: usize, lim: i64) -> i64 {
        if v == self.source {
            return lim;
        }
        let mut res = 0;
        let nxt_lv = self.level[v] - 1;
        while self.prog[v] != Self::NIL {
            let i = self.prog[v] as usize;
            let to = self.edges[i].0 as usize;
            if self.level[to] == nxt_lv && self.edges[i ^ 1].1 > 0 {
                let a = self.dfs(to, (lim - res).min(self.edges[i ^ 1].1));
                self.edges[i].1 += a;
                self.edges[i ^ 1].1 -= a;
                res += a;
                if res == lim {
                    return res;
                }
            }
            self.prog[v] = self.nxt[i];
        }
        self.level[v] = self.n as i32;
        res
    }

    /// 今ある辺での最大流。
    pub fn flow(&mut self) -> i64 {
        if self.calculated {
            return self.flow_ans;
        }
        self.calculated = true;
        let mut que = vec![0u32; self.n];
        loop {
            self.bfs(&mut que);
            if self.level[self.sink] == -1 {
                break;
            }
            self.prog.copy_from_slice(&self.head);
            self.flow_ans += self.dfs(self.sink, Self::INF);
            if self.flow_ans >= Self::INF {
                return Self::INF;
            }
        }
        self.flow_ans
    }

    /// 流れている辺 (frm, to, 流量)。
    pub fn get_flow_edges(&self) -> Vec<(usize, usize, i64)> {
        let mut res = Vec::new();
        for v in 0..self.n {
            let mut i = self.head[v];
            while i != Self::NIL {
                let (to, cap) = self.edges[i as usize];
                let f = self.init_cap[i as usize] - cap;
                if f > 0 {
                    res.push((v, to as usize, f));
                }
                i = self.nxt[i as usize];
            }
        }
        res
    }

    /// (最小カットの値, 各頂点が始点側にあるか)。
    /// 元の実装は `flow` の中の局所変数に距離を書くので、カットがいつも全頂点 1 になる。ここでは最後の BFS の結果を使う。
    pub fn cut(&mut self) -> (i64, Vec<bool>) {
        self.flow();
        (self.flow_ans, self.level.iter().map(|&l| l >= 0).collect())
    }

    /// 流れを source から sink への単純パスに分ける。(流量, 頂点の列) の組で返し、同じ道を通る分は 1 組にまとめる。
    /// 流量が大きくても組の数は辺の数程度で済む(1 本ずつ分けると流量に比例して時間もメモリも増える)。$O(M (N + M))$ 程度。
    pub fn path_decomposition(&mut self) -> Vec<(i64, Vec<usize>)> {
        self.flow();
        let mut to = vec![Vec::new(); self.n];
        for (a, b, f) in self.get_flow_edges() {
            to[a].push((b, f));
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
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn run_k_ary<const MINIMIZE: bool>() {
        let sign = if MINIMIZE { 1 } else { -1 };
        for _ in 0..1500 {
            let n = 1 + rng(4) as usize;
            let ks: Vec<usize> = (0..n).map(|_| 1 + rng(4) as usize).collect();
            let mut x = KAryOptimization::<MINIMIZE>::new(&ks);
            let mut c1 = Vec::new();
            let mut c2 = Vec::new();
            for _ in 0..rng(4) {
                let i = rng(n as u64) as usize;
                let cost: Vec<i64> = (0..ks[i]).map(|_| rnd(-10, 11)).collect();
                x.add_1(i, &cost);
                c1.push((i, cost));
            }
            for _ in 0..rng(4) {
                let (i, j) = (rng(n as u64) as usize, rng(n as u64) as usize);
                if i == j {
                    continue;
                }
                // Monge な行列: c[a][b] = r[a] + s[b] + Σ_{a' <= a, b' > b} d[a'][b'](d >= 0)
                let (h, w) = (ks[i], ks[j]);
                let d: Vec<Vec<i64>> = (0..h).map(|_| (0..w).map(|_| rnd(0, 4)).collect()).collect();
                let (r, s): (Vec<i64>, Vec<i64>) = (
                    (0..h).map(|_| rnd(-5, 6)).collect(),
                    (0..w).map(|_| rnd(-5, 6)).collect(),
                );
                let cost: Vec<Vec<i64>> = (0..h)
                    .map(|a| {
                        (0..w)
                            .map(|b| {
                                sign * (r[a]
                                    + s[b]
                                    + (1..=a).map(|p| (b + 1..w).map(|q| d[p][q]).sum::<i64>()).sum::<i64>())
                            })
                            .collect()
                    })
                    .collect();
                x.add_2(i, j, &cost);
                c2.push((i, j, cost));
            }
            let eval = |v: &[usize]| -> i64 {
                c1.iter().map(|(i, c)| c[v[*i]]).sum::<i64>() + c2.iter().map(|(i, j, c)| c[v[*i]][v[*j]]).sum::<i64>()
            };
            let mut best: Option<i64> = None;
            let mut v = vec![0usize; n];
            loop {
                let e = eval(&v);
                best = Some(best.map_or(e, |b| if MINIMIZE { b.min(e) } else { b.max(e) }));
                let mut i = 0;
                while i < n {
                    v[i] += 1;
                    if v[i] < ks[i] {
                        break;
                    }
                    v[i] = 0;
                    i += 1;
                }
                if i == n {
                    break;
                }
            }
            let (val, ans) = x.calc();
            assert_eq!(Some(val), best);
            assert!((0..n).all(|i| ans[i] < ks[i]));
            assert_eq!(eval(&ans), val);
        }
    }

    #[test]
    fn k_ary_brute() {
        run_k_ary::<true>();
        run_k_ary::<false>();
    }

    #[test]
    fn incremental_maxflow_vs_acl() {
        for _ in 0..1000 {
            let n = 2 + rng(5) as usize;
            let (s, t) = (0, n - 1);
            let mut g = IncrementalMaxFlow::new(n, s, t);
            let mut es = Vec::new();
            for _ in 0..1 + rng(5) {
                for _ in 0..rng(4) {
                    let (a, b, c, rc) = (rng(n as u64) as usize, rng(n as u64) as usize, rnd(0, 4), rnd(0, 3));
                    g.add(a, b, c, rc);
                    if a != b {
                        es.push((a, b, c));
                        es.push((b, a, rc));
                    }
                }
                let mut h = MfGraph::<i64>::new(n);
                for &(a, b, c) in &es {
                    h.add_edge(a, b, c);
                }
                let want = h.flow(s, t);
                assert_eq!(g.flow(), want);
                let (val, side) = g.cut();
                assert_eq!(val, want);
                assert!(side[s] && !side[t]);
                assert_eq!(
                    es.iter().filter(|e| side[e.0] && !side[e.1]).map(|e| e.2).sum::<i64>(),
                    want
                );
                // 流量保存
                let mut bal = vec![0i64; n];
                for (a, b, f) in g.get_flow_edges() {
                    bal[a] -= f;
                    bal[b] += f;
                }
                for v in 0..n {
                    assert_eq!(
                        bal[v],
                        if v == s {
                            -want
                        } else if v == t {
                            want
                        } else {
                            0
                        }
                    );
                }
                let paths = g.path_decomposition();
                assert_eq!(paths.iter().map(|p| p.0).sum::<i64>(), want);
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
    }

    #[test]
    fn path_decomposition_large_flow() {
        // 流量 2^40 でも 1 組で返る(1 本ずつ分けると終わらない)
        let big = 1i64 << 40;
        let mut g = IncrementalMaxFlow::new(4, 0, 3);
        g.add(0, 1, big, 0);
        g.add(1, 3, big, 0);
        g.add(0, 2, 3, 0);
        g.add(2, 3, 3, 0);
        let mut paths = g.path_decomposition();
        paths.sort();
        assert_eq!(paths, vec![(3, vec![0, 2, 3]), (big, vec![0, 1, 3])]);
    }
}
