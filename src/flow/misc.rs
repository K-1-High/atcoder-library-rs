//! 移植元: https://maspypy.github.io/library/flow/hungarian.hpp
//!         https://maspypy.github.io/library/flow/maxflow_with_lower_bound.hpp
//!         https://maspypy.github.io/library/flow/binary_optimization.hpp

use ac_library::MfGraph;
use rustc_hash::FxHashMap;

// region: Hungarian
/// 割当問題(ハンガリアン法)。n 行 m 列(n <= m)の費用行列で、各行に相異なる列を割り当てて和を最小に
/// (`MINIMIZE = false` なら最大に)する。$O(n^2 m)$。
///
/// 返り値は (最適値, 行 i に割り当てた列, 行のポテンシャル x, 列のポテンシャル y)。
/// ポテンシャルは双対問題「x[i] + y[j] <= c[i][j] のもとで Σx + Σy を最大化」の解(最大化のときは符号を反転した行列について)。
pub fn hungarian<const MINIMIZE: bool>(c: &[Vec<i64>]) -> (i64, Vec<usize>, Vec<i64>, Vec<i64>) {
    const INF: i64 = 1 << 60;
    if c.is_empty() {
        return (0, Vec::new(), Vec::new(), Vec::new());
    }
    let (n, m) = (c.len() + 1, c[0].len() + 1);
    assert!(n <= m);
    let sign = if MINIMIZE { 1 } else { -1 };
    // 行・列とも 1 始まり。0 番目は番兵
    let a = |i: usize, j: usize| sign * c[i - 1][j - 1];
    let (mut p, mut way) = (vec![0usize; m], vec![0usize; m]);
    let (mut x, mut y) = (vec![0i64; n], vec![0i64; m]);
    for i in 1..n {
        p[0] = i;
        let mut min_v = vec![INF; m];
        let mut used = vec![false; m];
        let mut j0 = 0;
        while p[j0] != 0 {
            let i0 = p[j0];
            let mut j1 = 0;
            used[j0] = true;
            let mut delta = INF;
            for j in 1..m {
                if used[j] {
                    continue;
                }
                let cur = a(i0, j) - x[i0] - y[j];
                if cur < min_v[j] {
                    min_v[j] = cur;
                    way[j] = j0;
                }
                if min_v[j] < delta {
                    delta = min_v[j];
                    j1 = j;
                }
            }
            for j in 0..m {
                if used[j] {
                    x[p[j]] += delta;
                    y[j] -= delta;
                } else {
                    min_v[j] -= delta;
                }
            }
            j0 = j1;
        }
        loop {
            p[j0] = p[way[j0]];
            j0 = way[j0];
            if j0 == 0 {
                break;
            }
        }
    }
    let res = -y[0];
    let mut mate = vec![0; n];
    for j in 1..m {
        mate[p[j]] = j - 1;
    }
    (
        if MINIMIZE { res } else { -res },
        mate[1..].to_vec(),
        x[1..].to_vec(),
        y[1..].to_vec(),
    )
}

/// 行数 n が列数 m より多くてもよい版。`n <= m` なら全行に、`n > m` なら m 行だけに相異なる列を割り当てて和を最小(最大)にする。
/// 割り当てない行は `None`。転置を呼び出し側で書かなくてよい。$O(\min(n, m)^2 \max(n, m))$。(最適値, 行 i に割り当てた列)。
pub fn hungarian_rect<const MINIMIZE: bool>(c: &[Vec<i64>]) -> (i64, Vec<Option<usize>>) {
    if c.is_empty() || c.len() <= c[0].len() {
        let (best, mate, _, _) = hungarian::<MINIMIZE>(c);
        return (best, mate.into_iter().map(Some).collect());
    }
    let ct: Vec<Vec<i64>> = (0..c[0].len()).map(|j| c.iter().map(|r| r[j]).collect()).collect();
    let (best, mate, _, _) = hungarian::<MINIMIZE>(&ct);
    let mut res = vec![None; c.len()];
    for (j, &i) in mate.iter().enumerate() {
        res[i] = Some(j);
    }
    (best, res)
}
// endregion

// region: MaxFlowWithLowerBound
/// 各辺に対応する MfGraph 上の辺番号
type EdgeIds = (Option<usize>, Option<usize>, Option<usize>);

/// 各辺に流量の下限と上限がある最大流。下限を満たす流れがなければ `None`。
/// 下限のぶんを「仮の始点から行き先へ」「出どころから仮の終点へ」の辺に分け、4回の最大流で求める。
pub struct MaxFlowWithLowerBound {
    n: usize,
    s: usize,
    t: usize,
    dat: Vec<(usize, usize, i64, i64)>,
    /// `flow` のあとに入る、辺ごとの流量
    flows: Vec<i64>,
}

impl MaxFlowWithLowerBound {
    pub fn new(n: usize, s: usize, t: usize) -> Self {
        assert!(s < n && t < n);
        Self {
            n,
            s,
            t,
            dat: Vec::new(),
            flows: Vec::new(),
        }
    }

    /// frm から to へ、流量が lo 以上 hi 以下の辺。
    pub fn add(&mut self, frm: usize, to: usize, lo: i64, hi: i64) {
        assert!(frm < self.n && to < self.n && 0 <= lo && lo <= hi);
        self.dat.push((frm, to, lo, hi));
    }

    /// 辺を「本体」「仮の始点から」「仮の終点へ」に分けたグラフ。ids は辺ごとのそれぞれの辺番号。
    fn build(&self) -> (MfGraph<i64>, Vec<EdgeIds>) {
        let (ss, tt) = (self.n, self.n + 1);
        let mut g = MfGraph::<i64>::new(self.n + 2);
        let mut ids = Vec::with_capacity(self.dat.len());
        for &(frm, to, lo, hi) in &self.dat {
            let mut id = (None, None, None);
            if frm != to {
                if lo < hi {
                    id.0 = Some(g.add_edge(frm, to, hi - lo));
                }
                if lo > 0 {
                    id.1 = Some(g.add_edge(ss, to, lo));
                    id.2 = Some(g.add_edge(frm, tt, lo));
                }
            }
            ids.push(id);
        }
        (g, ids)
    }

    /// 下限ぶんの辺がすべて飽和していれば、下限を満たす流れがある。満たせば辺ごとの流量を `flows` に入れる。
    fn settle(&mut self, g: &MfGraph<i64>, ids: &[(Option<usize>, Option<usize>, Option<usize>)]) -> bool {
        for id in ids {
            for e in [id.1, id.2].into_iter().flatten() {
                let e = g.get_edge(e);
                if e.flow < e.cap {
                    return false;
                }
            }
        }
        self.flows = self
            .dat
            .iter()
            .zip(ids)
            .map(|(&(_, _, lo, _), id)| lo + id.0.map_or(0, |e| g.get_edge(e).flow))
            .collect();
        true
    }

    /// s から t への最大流量。下限を満たせなければ `None`。
    pub fn flow(&mut self) -> Option<i64> {
        let (n, s, t) = (self.n, self.s, self.t);
        let (ss, tt) = (n, n + 1);
        let (mut g, ids) = self.build();
        // 最初の 2 回で下限ぶんを流し切り、残りの余裕で s から t へ流す。s から t への流量は c + d
        g.flow(ss, tt);
        g.flow(ss, t);
        let c = g.flow(s, tt);
        let d = g.flow(s, t);
        self.settle(&g, &ids).then_some(c + d)
    }

    /// s から t への最小流量。下限を満たせなければ `None`。
    /// t から s へ上限なしの辺を足して下限を満たす流れを1つ作り、そのあと t から s へ流し戻せるだけ戻す。
    /// 「必ず通る辺がある中での最小」を、自前で逆向きに流し直さずに求められる。最大流2回ぶん。
    /// t から出る辺・s へ入る辺があると、流し戻しにそれが使われて負の値になりうるので、そのような辺は無い前提。
    pub fn min_flow(&mut self) -> Option<i64> {
        let (n, s, t) = (self.n, self.s, self.t);
        let (mut g, ids) = self.build();
        let back = g.add_edge(t, s, i64::MAX / 4);
        g.flow(n, n + 1);
        let first = g.get_edge(back).flow;
        // 戻し用の辺を消してから、t から s へ流し戻した分が減らせる量
        g.change_edge(back, 0, 0);
        let undo = g.flow(t, s);
        self.settle(&g, &ids).then_some(first - undo)
    }

    /// `add` した順の (frm, to, 流量)。`flow` が `Some` を返したあとに呼ぶ。
    pub fn get_flow_result(&self) -> Vec<(usize, usize, i64)> {
        self.dat
            .iter()
            .zip(&self.flows)
            .map(|(&(a, b, _, _), &f)| (a, b, f))
            .collect()
    }
}
// endregion

// region: BinaryOptimization
/// 0/1 変数 n 個について、1変数・2変数・3変数の費用の和を最小化(`MINIMIZE = false` なら最大化)する。
/// 各費用が劣モジュラ(最大化なら優モジュラ)なら、最小カットに直せる(いわゆる「燃やす埋める」)。
pub struct BinaryOptimization<const MINIMIZE: bool> {
    n: usize,
    nxt: usize,
    source: usize,
    sink: usize,
    base_cost: i64,
    edges: FxHashMap<(usize, usize), i64>,
}

impl<const MINIMIZE: bool> BinaryOptimization<MINIMIZE> {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            nxt: n + 2,
            source: n,
            sink: n + 1,
            base_cost: 0,
            edges: FxHashMap::default(),
        }
    }

    #[inline]
    fn sg(x: i64) -> i64 {
        if MINIMIZE { x } else { -x }
    }

    /// x_i を 0 / 1 にしたときの費用。
    pub fn add_1(&mut self, i: usize, x0: i64, x1: i64) {
        assert!(i < self.n);
        self.add_1_inner(i, Self::sg(x0), Self::sg(x1));
    }

    /// (x_i, x_j) = (0,0), (0,1), (1,0), (1,1) のときの費用。
    /// 劣モジュラ(x00 + x11 <= x01 + x10。最大化なら逆向き)であること。
    pub fn add_2(&mut self, i: usize, j: usize, x00: i64, x01: i64, x10: i64, x11: i64) {
        assert!(i != j && i < self.n && j < self.n);
        self.add_2_inner(i, j, Self::sg(x00), Self::sg(x01), Self::sg(x10), Self::sg(x11));
    }

    /// (x_i, x_j, x_k) の8通りの費用。`x[4a + 2b + c]` が (x_i, x_j, x_k) = (a, b, c) のとき。劣モジュラであること。
    pub fn add_3(&mut self, i: usize, j: usize, k: usize, x: [i64; 8]) {
        assert!(i != j && i != k && j != k && i < self.n && j < self.n && k < self.n);
        self.add_3_inner(i, j, k, x.map(Self::sg));
    }

    /// (最適値, 各変数の値)。
    pub fn calc(&self) -> (i64, Vec<bool>) {
        let mut g = MfGraph::<i64>::new(self.nxt);
        for (&(a, b), &cap) in &self.edges {
            g.add_edge(a, b, cap);
        }
        let val = g.flow(self.source, self.sink) + self.base_cost;
        // 始点側に残った変数が 0、終点側が 1
        let reach = g.min_cut(self.source);
        (Self::sg(val), (0..self.n).map(|v| !reach[v]).collect())
    }

    fn add_edge(&mut self, i: usize, j: usize, t: i64) {
        assert!(t >= 0);
        if t > 0 {
            *self.edges.entry((i, j)).or_insert(0) += t;
        }
    }

    fn add_1_inner(&mut self, i: usize, x0: i64, x1: i64) {
        if x0 <= x1 {
            self.base_cost += x0;
            self.add_edge(self.source, i, x1 - x0);
        } else {
            self.base_cost += x1;
            self.add_edge(i, self.sink, x0 - x1);
        }
    }

    fn add_2_inner(&mut self, i: usize, j: usize, x00: i64, x01: i64, x10: i64, x11: i64) {
        assert!(x00 + x11 <= x01 + x10, "劣モジュラでない");
        self.add_1_inner(i, x00, x10);
        self.add_1_inner(j, 0, x11 - x10);
        self.add_edge(i, j, x01 + x10 - x00 - x11);
    }

    fn add_3_inner(&mut self, i: usize, j: usize, k: usize, x: [i64; 8]) {
        let [x000, x001, x010, x011, x100, x101, x110, x111] = x;
        let p = x000 - x100 - x010 - x001 + x110 + x101 + x011 - x111;
        let aux = self.nxt;
        self.nxt += 1;
        if p > 0 {
            self.base_cost += x000;
            self.add_1_inner(i, 0, x100 - x000);
            self.add_1_inner(j, 0, x010 - x000);
            self.add_1_inner(k, 0, x001 - x000);
            self.add_2_inner(i, j, 0, 0, 0, x000 + x110 - x100 - x010);
            self.add_2_inner(i, k, 0, 0, 0, x000 + x101 - x100 - x001);
            self.add_2_inner(j, k, 0, 0, 0, x000 + x011 - x010 - x001);
            // 全部 1 のときだけ p 得をする(それ以外は p かかる)
            self.base_cost -= p;
            self.add_edge(i, aux, p);
            self.add_edge(j, aux, p);
            self.add_edge(k, aux, p);
            self.add_edge(aux, self.sink, p);
        } else {
            let p = -p;
            self.base_cost += x111;
            // 元のコードはこの3行がすべて変数 i になっている(j, k のはず)
            self.add_1_inner(i, x011 - x111, 0);
            self.add_1_inner(j, x101 - x111, 0);
            self.add_1_inner(k, x110 - x111, 0);
            self.add_2_inner(i, j, x111 + x001 - x011 - x101, 0, 0, 0);
            self.add_2_inner(i, k, x111 + x010 - x011 - x110, 0, 0, 0);
            self.add_2_inner(j, k, x111 + x100 - x101 - x110, 0, 0, 0);
            // 全部 0 のときだけ p 得をする
            self.base_cost -= p;
            self.add_edge(aux, i, p);
            self.add_edge(aux, j, p);
            self.add_edge(aux, k, p);
            self.add_edge(self.source, aux, p);
        }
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

    fn run_hungarian<const MINIMIZE: bool>() {
        for _ in 0..500 {
            let n = rng(5) as usize;
            let m = n + rng(3) as usize;
            let c: Vec<Vec<i64>> = (0..n).map(|_| (0..m).map(|_| rnd(-20, 21)).collect()).collect();
            // 全部の割り当て
            fn rec(c: &[Vec<i64>], i: usize, used: u32, sum: i64, min: bool, best: &mut Option<i64>) {
                if i == c.len() {
                    *best = Some(best.map_or(sum, |b| if min { b.min(sum) } else { b.max(sum) }));
                    return;
                }
                for j in 0..c[i].len() {
                    if used & (1 << j) == 0 {
                        rec(c, i + 1, used | 1 << j, sum + c[i][j], min, best);
                    }
                }
            }
            let mut best = None;
            rec(&c, 0, 0, 0, MINIMIZE, &mut best);
            let (ans, mate, x, y) = hungarian::<MINIMIZE>(&c);
            assert_eq!(ans, best.unwrap());
            assert_eq!((0..n).map(|i| c[i][mate[i]]).sum::<i64>(), ans);
            let mut cols = mate.clone();
            cols.sort_unstable();
            cols.dedup();
            assert_eq!(cols.len(), n);
            // 双対の実行可能性と、値の一致
            let sign = if MINIMIZE { 1 } else { -1 };
            if n > 0 {
                for i in 0..n {
                    for j in 0..m {
                        assert!(x[i] + y[j] <= sign * c[i][j]);
                    }
                }
                assert_eq!(x.iter().sum::<i64>() + y.iter().sum::<i64>(), sign * ans);
            }
        }
    }

    #[test]
    fn hungarian_naive() {
        run_hungarian::<true>();
        run_hungarian::<false>();
    }

    #[test]
    fn hungarian_rect_naive() {
        for _ in 0..300 {
            let (n, m) = (1 + rng(5) as usize, 1 + rng(5) as usize);
            let c: Vec<Vec<i64>> = (0..n).map(|_| (0..m).map(|_| rnd(-20, 21)).collect()).collect();
            for min in [true, false] {
                // 全行 → 全列の部分集合への単射を、k = min(n, m) 個選ぶ全通り
                fn rec(c: &[Vec<i64>], i: usize, used: u32, left: usize, sum: i64, min: bool, best: &mut Option<i64>) {
                    if left == 0 {
                        *best = Some(best.map_or(sum, |b| if min { b.min(sum) } else { b.max(sum) }));
                        return;
                    }
                    if i == c.len() || c.len() - i < left {
                        return;
                    }
                    rec(c, i + 1, used, left, sum, min, best);
                    for j in 0..c[i].len() {
                        if used >> j & 1 == 0 {
                            rec(c, i + 1, used | 1 << j, left - 1, sum + c[i][j], min, best);
                        }
                    }
                }
                let mut best = None;
                rec(&c, 0, 0, n.min(m), 0, min, &mut best);
                let (ans, mate) = if min { hungarian_rect::<true>(&c) } else { hungarian_rect::<false>(&c) };
                assert_eq!(ans, best.unwrap());
                let cols: Vec<usize> = mate.iter().flatten().copied().collect();
                assert_eq!(cols.len(), n.min(m));
                assert_eq!(cols.iter().collect::<std::collections::HashSet<_>>().len(), cols.len());
                assert_eq!(mate.iter().enumerate().filter_map(|(i, j)| j.map(|j| c[i][j])).sum::<i64>(), ans);
            }
        }
    }

    #[test]
    fn lower_bound_flow() {
        for _ in 0..2000 {
            let n = 2 + rng(3) as usize;
            let m = rng(6) as usize;
            let (s, t) = (0, n - 1);
            let es: Vec<(usize, usize, i64, i64)> = (0..m)
                .map(|_| {
                    let (lo, w) = (rnd(0, 2), rnd(0, 3));
                    (rng(n as u64) as usize, rng(n as u64) as usize, lo, lo + w)
                })
                .collect();
            // 辺の流量を全通り
            let mut best: Option<i64> = None;
            let mut worst: Option<i64> = None;
            let mut f: Vec<i64> = es.iter().map(|e| e.2).collect();
            'outer: loop {
                let mut bal = vec![0i64; n];
                for (e, &x) in es.iter().zip(&f) {
                    bal[e.0] -= x;
                    bal[e.1] += x;
                }
                // s は湧き出すだけ、t は吸い込むだけ(t から s へ逆流するものは流れと認めない)
                if bal[t] >= 0 && (0..n).all(|v| v == s || v == t || bal[v] == 0) {
                    best = Some(best.map_or(bal[t], |b| b.max(bal[t])));
                    worst = Some(worst.map_or(bal[t], |b| b.min(bal[t])));
                }
                let mut i = 0;
                loop {
                    if i == m {
                        break 'outer;
                    }
                    f[i] += 1;
                    if f[i] <= es[i].3 {
                        break;
                    }
                    f[i] = es[i].2;
                    i += 1;
                }
            }
            let mut g = MaxFlowWithLowerBound::new(n, s, t);
            es.iter().for_each(|&(a, b, lo, hi)| g.add(a, b, lo, hi));
            let got = g.flow();
            assert_eq!(got, best, "{:?}", es);
            if let Some(v) = got {
                let res = g.get_flow_result();
                let mut bal = vec![0i64; n];
                for (e, &(a, b, x)) in es.iter().zip(&res) {
                    assert!((a, b) == (e.0, e.1) && e.2 <= x && x <= e.3);
                    bal[a] -= x;
                    bal[b] += x;
                }
                assert!((1..n - 1).all(|u| bal[u] == 0));
                assert_eq!(bal[t], v);
            }
            if !es.iter().any(|e| e.0 == t || e.1 == s) {
                let mut g2 = MaxFlowWithLowerBound::new(n, s, t);
                es.iter().for_each(|&(a, b, lo, hi)| g2.add(a, b, lo, hi));
                // t から出る辺・s へ入る辺があるときは min_flow の対象外
                assert_eq!(g2.min_flow(), worst, "min {:?}", es);
                if let Some(v) = worst {
                    let mut bal = vec![0i64; n];
                    for (e, &(a, b, x)) in es.iter().zip(&g2.get_flow_result()) {
                        assert!(e.2 <= x && x <= e.3);
                        bal[a] -= x;
                        bal[b] += x;
                    }
                    assert!((1..n - 1).all(|u| bal[u] == 0));
                    assert_eq!(bal[t], v);
                }
            }
        }
    }

    fn run_binary<const MINIMIZE: bool>() {
        let sign = if MINIMIZE { 1 } else { -1 };
        for _ in 0..1000 {
            let n = 3 + rng(4) as usize;
            let mut opt = BinaryOptimization::<MINIMIZE>::new(n);
            // 費用の表(符号を付ける前は劣モジュラに作る)
            let mut cost = vec![0i64; 1 << n];
            for _ in 0..rng(8) {
                let mut vs: Vec<usize> = (0..n).collect();
                for i in (1..n).rev() {
                    vs.swap(i, rng(i as u64 + 1) as usize);
                }
                let (i, j, k) = (vs[0], vs[1], vs[2]);
                match rng(3) {
                    0 => {
                        let (x0, x1) = (rnd(-10, 11), rnd(-10, 11));
                        opt.add_1(i, sign * x0, sign * x1);
                        (0..1 << n).for_each(|s| cost[s] += if s & (1 << i) != 0 { x1 } else { x0 });
                    }
                    1 => {
                        let (x00, x11, x01) = (rnd(-10, 11), rnd(-10, 11), rnd(-10, 11));
                        let x10 = x00 + x11 - x01 + rnd(0, 8);
                        opt.add_2(i, j, sign * x00, sign * x01, sign * x10, sign * x11);
                        let t = [x00, x01, x10, x11];
                        (0..1 << n).for_each(|s| cost[s] += t[(s >> i & 1) * 2 + (s >> j & 1)]);
                    }
                    _ => {
                        // 1変数・2変数の劣モジュラな項と「全部 0」「全部 1」の利得の和は劣モジュラ
                        let mut t = [0i64; 8];
                        let (u, pair) = ([rnd(-5, 6), rnd(-5, 6), rnd(-5, 6)], [rnd(0, 6), rnd(0, 6), rnd(0, 6)]);
                        let (g0, g1) = (rnd(0, 6), rnd(0, 6));
                        for idx in 0..8usize {
                            let b = [idx >> 2 & 1, idx >> 1 & 1, idx & 1];
                            t[idx] = (0..3).map(|q| u[q] * b[q] as i64).sum::<i64>()
                                + pair[0] * (b[0] != b[1]) as i64
                                + pair[1] * (b[0] != b[2]) as i64
                                + pair[2] * (b[1] != b[2]) as i64
                                - g0 * (idx == 0) as i64
                                - g1 * (idx == 7) as i64;
                        }
                        opt.add_3(i, j, k, t.map(|v| sign * v));
                        (0..1 << n).for_each(|s| cost[s] += t[(s >> i & 1) * 4 + (s >> j & 1) * 2 + (s >> k & 1)]);
                    }
                }
            }
            let best = *cost.iter().min().unwrap();
            let (val, xs) = opt.calc();
            assert_eq!(val, sign * best);
            let s = (0..n).fold(0, |s, v| s | (xs[v] as usize) << v);
            assert_eq!(cost[s], best);
        }
    }

    #[test]
    fn binary_optimization() {
        run_binary::<true>();
        run_binary::<false>();
    }
}
