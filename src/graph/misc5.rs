//! 移植元: https://maspypy.github.io/library/graph/tree_dp/subtree_diameter.hpp
//! ほか tree_dp/subtree_hash.hpp, tree_dp/O_NK_rerooting_tree_dp.hpp, optimal_product_on_tree.hpp,
//! maximum_independent_set.hpp, maximum_independent_set_weighted.hpp, all_cycle_common_vertices.hpp

use crate::graph::base::Graph;
use crate::graph::basic::{find_cycle_directed, toposort};
use crate::graph::tree::Tree;
use crate::graph::tree_dp::RerootingDp;
use crate::modint::modint61::ModInt61;
use crate::random::rng;
use ac_library::{Dsu, Monoid, SccGraph};

// region: SubtreeDiameter requires=RerootingDp
/// 木の「ある頂点を根にしたときの、ある頂点の部分木」の直径を全部求める(全方位木 DP)。
/// 値は (端点, 端点, 直径の長さ)。辺を 1 本切ったときの両側の直径、のような問いに使う。
pub struct SubtreeDiameter {
    /// v を根にした木全体
    pub dp: Vec<(usize, usize, i64)>,
    /// 元の根で見た v の部分木
    pub dp_subtree: Vec<(usize, usize, i64)>,
    /// 辺 parent[v]-v を切ったときの parent[v] 側
    pub dp_parent: Vec<(usize, usize, i64)>,
}

impl SubtreeDiameter {
    pub fn new(tree: &Tree<i64>) -> Self {
        // (直径, 端点, 端点, 根から出る最長の道の長さ, その端点)
        type D = Option<(i64, usize, usize, i64, usize)>;
        let merge = |a: &D, b: &D| -> D {
            let (Some(a), Some(b)) = (a, b) else { return a.or(*b) };
            let (mut a, b) = if a.0 < b.0 { (*b, *a) } else { (*a, *b) };
            if a.3 + b.3 > a.0 {
                a.0 = a.3 + b.3;
                a.1 = a.4;
                a.2 = b.4;
            }
            if b.3 > a.3 {
                a.3 = b.3;
                a.4 = b.4;
            }
            Some(a)
        };
        let add_root = |a: &D, v: usize| -> D { a.or(Some((0, v, v, 0, v))) };
        let lift = |a: &D, c: usize, p: usize| -> D {
            let mut a = a.unwrap();
            a.3 += (tree.depth_weighted[c] - tree.depth_weighted[p]).abs();
            if a.3 > a.0 {
                a.0 = a.3;
                a.1 = p;
                a.2 = a.4;
            }
            Some(a)
        };
        let dp = RerootingDp::new(tree, merge, add_root, lift, None);
        let conv = |v: &Vec<D>| -> Vec<(usize, usize, i64)> {
            v.iter().map(|d| d.map_or((0, 0, 0), |d| (d.1, d.2, d.0))).collect()
        };
        SubtreeDiameter {
            dp: conv(&dp.dp),
            dp_subtree: conv(&dp.dp_subtree),
            dp_parent: conv(&dp.dp_parent),
        }
    }

    /// 木を root で根付けたときの、v の部分木の直径 (端点, 端点, 長さ)。
    pub fn get(&self, tree: &Tree<i64>, v: usize, root: usize) -> (usize, usize, i64) {
        if root == v {
            return self.dp[v];
        }
        if !tree.in_subtree(root, v) {
            return self.dp_subtree[v];
        }
        self.dp_parent[tree.jump(v, root, 1).unwrap()]
    }
}
// endregion

// region: SubtreeHash requires=RerootingDp,ModInt61,Rng
static SUBTREE_HASH_BASE: std::sync::Mutex<Vec<ModInt61>> = std::sync::Mutex::new(Vec::new());

/// 根付き木の同型判定用のハッシュを、全部の「根の取り方 × 部分木」について求める(全方位木 DP)。
/// 高さ d の部分木のハッシュは Π (子のハッシュ + 乱数[d])。乱数は木をまたいで共有するので、別々の木どうしも比べられる。
pub struct SubtreeHash {
    /// v を根にした木全体
    pub dp: Vec<u64>,
    /// 元の根で見た v の部分木
    pub dp_subtree: Vec<u64>,
    /// 辺 parent[v]-v を切ったときの parent[v] 側
    pub dp_parent: Vec<u64>,
}

impl SubtreeHash {
    pub fn new<T>(tree: &Tree<T>) -> Self
    where
        T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
    {
        let base: Vec<ModInt61> = {
            let mut b = SUBTREE_HASH_BASE.lock().unwrap();
            while b.len() <= tree.n {
                b.push(ModInt61::new(rng(ModInt61::MOD)));
            }
            b.clone()
        };
        // (高さ, ハッシュ)
        type D = (usize, ModInt61);
        let dp = RerootingDp::new(
            tree,
            |a: &D, b: &D| (a.0.max(b.0), a.1 * b.1),
            |a: &D, _| (a.0 + 1, a.1),
            |a: &D, _, _| (a.0, a.1 + base[a.0]),
            (0, ModInt61::new(1)),
        );
        let conv = |v: &Vec<D>| -> Vec<u64> { v.iter().map(|d| d.1.val()).collect() };
        SubtreeHash {
            dp: conv(&dp.dp),
            dp_subtree: conv(&dp.dp_subtree),
            dp_parent: conv(&dp.dp_parent),
        }
    }

    /// 木を root で根付けたときの、v の部分木のハッシュ。
    pub fn get<T>(&self, tree: &Tree<T>, v: usize, root: usize) -> u64
    where
        T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
    {
        if root == v {
            return self.dp[v];
        }
        if !tree.in_subtree(root, v) {
            return self.dp_subtree[v];
        }
        self.dp_parent[tree.jump(v, root, 1).unwrap()]
    }
}
// endregion

// region: OnkRerootingTreeDp requires=Graph
/// 添字が [l, r) の配列。
#[derive(Clone, Debug)]
pub struct OffsetVec<T> {
    pub off: usize,
    pub dat: Vec<T>,
}

impl<T: Clone> OffsetVec<T> {
    pub fn new(l: usize, r: usize, t: T) -> Self {
        OffsetVec {
            off: l,
            dat: vec![t; r - l],
        }
    }
    pub fn l(&self) -> usize {
        self.off
    }
    pub fn r(&self) -> usize {
        self.off + self.dat.len()
    }
    /// 範囲外なら `None`。
    pub fn get(&self, i: usize) -> Option<&T> {
        i.checked_sub(self.off).and_then(|k| self.dat.get(k))
    }
    pub fn set(&mut self, i: usize, t: T) {
        self.dat[i - self.off] = t;
    }
}

/// 「部分木の大きさ」を添字に持つ 2 乗の木 DP の全方位版。各頂点を根にしたときの添字 K 付近の値だけが要るなら O(NK)。
/// 値は `OffsetVec<T>`(添字 = 使う頂点数など)。関数は、出力の添字の範囲 [l, r) を受け取ってその分だけ計算する。
/// 入力の配列の範囲外の添字は「0 通り」とみなしてよい。
/// - `f_ee(a, b, l, r)`: 根を持たない木(子の枝の集まり)どうしを合わせる
/// - `f_ev(a, v, l, r)`: 枝の集まりに根 v を付けて、v を根とする木にする
/// - `f_ve(a, v, p, l, r)`: v を根とする木に親 p への辺を付けて、p から見た枝にする
/// - `get_ans(a, v)`: v の全部の枝を合わせたもの(添字 K-1, K を含む)から答えを取り出す
pub fn o_nk_rerooting_tree_dp<C: Copy, T: Clone, R: Clone + Default>(
    g: &Graph<C, false>,
    k: usize,
    f_ee: impl Fn(&OffsetVec<T>, &OffsetVec<T>, usize, usize) -> OffsetVec<T>,
    f_ev: impl Fn(&OffsetVec<T>, usize, usize, usize) -> OffsetVec<T>,
    f_ve: impl Fn(&OffsetVec<T>, usize, usize, usize, usize) -> OffsetVec<T>,
    get_ans: impl Fn(&OffsetVec<T>, usize) -> R,
    id: T,
) -> Vec<R> {
    let n = g.n();
    if n == 0 {
        return vec![];
    }
    let mut order = vec![0usize];
    let mut par = vec![usize::MAX; n];
    let mut sz = vec![1usize; n];
    let mut ch: Vec<Vec<usize>> = vec![vec![]; n];
    let mut i = 0;
    while i < order.len() {
        let v = order[i];
        i += 1;
        for e in &g[v] {
            if e.to != par[v] {
                order.push(e.to);
                par[e.to] = v;
                ch[v].push(e.to);
            }
        }
    }
    for &v in order.iter().skip(1).rev() {
        sz[par[v]] += sz[v];
    }
    let empty = OffsetVec::new(0, 1, id.clone());
    // dp_down[v]: v の子の枝を全部合わせたもの
    // dp_prefix[c]: c の親の枝のうち、c より前のものを合わせたもの
    // dp_up[v]: v の親側の枝
    let mut dp_down = vec![empty.clone(); n];
    let mut dp_prefix = vec![empty.clone(); n];
    let mut dp_up = vec![empty.clone(); n];
    for &v in order.iter().rev() {
        let mut x = empty.clone();
        let mut tot = 0;
        for &c in &ch[v] {
            dp_prefix[c] = x.clone();
            let r = k.min(sz[c]) + 1;
            let y = f_ev(&dp_down[c], c, 0, r);
            let y = f_ve(&y, c, v, 0, r);
            tot += sz[c];
            x = f_ee(&x, &y, 0, tot.min(k) + 1);
        }
        dp_down[v] = x;
    }
    let mut ans = vec![R::default(); n];
    for &v in &order {
        let mut x = dp_up[v].clone();
        let mut s = sz[v];
        for &c in ch[v].iter().rev() {
            let y = f_ee(&x, &dp_prefix[c], k.saturating_sub(sz[c] + 1), k + 1);
            let y = f_ev(&y, v, k.saturating_sub(sz[c]), k + 1);
            dp_up[c] = f_ve(&y, v, c, k.saturating_sub(sz[c]), k + 1);
            s -= sz[c];
            let r = k.min(sz[c]) + 1;
            let y = f_ev(&dp_down[c], c, 0, r);
            let y = f_ve(&y, c, v, 0, r);
            x = f_ee(&x, &y, k.saturating_sub(s), k + 1);
        }
        ans[v] = get_ans(&x, v);
    }
    ans
}
// endregion

// region: OptimalProductOnTree requires=Tree
/// 根付き木の各頂点にモノイドの元があり、「親を子より先に」の順(トポロジカル順)に全部掛けるとき、
/// 積が最良になる順番を求める。`compare(x, y)` は「x の塊を y の塊より先に置きたい」とき true。
/// 交換しても損をしない比較(x, y の順が y, x の順より良い ⟺ compare(x, y))であること。
/// 戻り値は (頂点の順番, 積)。O(N log N)。
pub fn optimal_product_on_tree<T, M: Monoid>(
    tree: &Tree<T>,
    a: Vec<M::S>,
    compare: impl Fn(&M::S, &M::S) -> bool,
) -> (Vec<usize>, M::S) {
    const NIL: usize = usize::MAX;
    let n = tree.n;
    let root = tree.order[0];
    let mut a = a;
    let mut head: Vec<usize> = (0..n).collect();
    let mut tail: Vec<usize> = (0..n).collect();
    let mut nxt = vec![NIL; n];
    let mut uf = Dsu::new(n);
    // 根以外の塊のうち、最も先に置きたいものをセグ木で取る
    let size = n.next_power_of_two();
    let mut seg = vec![NIL; 2 * size];
    let pick = |a: &[M::S], x: usize, y: usize| -> usize {
        if x == NIL {
            y
        } else if y == NIL || compare(&a[x], &a[y]) {
            x
        } else {
            y
        }
    };
    for i in 0..n {
        if i != root {
            seg[size + i] = i;
        }
    }
    for i in (1..size).rev() {
        seg[i] = pick(&a, seg[2 * i], seg[2 * i + 1]);
    }
    for _ in 1..n {
        let v = seg[1];
        let lv = uf.leader(v);
        let (ha, tb) = (head[lv], tail[lv]);
        let p = uf.leader(tree.parent[ha].unwrap());
        let (hc, td) = (head[p], tail[p]);
        let pv = M::binary_operation(&a[p], &a[v]);
        let w = uf.merge(p, v);
        a[w] = pv;
        head[w] = hc;
        tail[w] = tb;
        nxt[td] = ha;
        let in_root = uf.same(w, root);
        for x in [v, p] {
            let val = if x == w && !in_root { x } else { NIL };
            let mut i = x + size;
            seg[i] = val;
            while i > 1 {
                i /= 2;
                seg[i] = pick(&a, seg[2 * i], seg[2 * i + 1]);
            }
        }
    }
    let mut ord = vec![root];
    while nxt[*ord.last().unwrap()] != NIL {
        ord.push(nxt[*ord.last().unwrap()]);
    }
    (ord, a[uf.leader(root)].clone())
}
// endregion

// region: MaximumIndependentSet requires=Graph
/// 最大独立集合(頂点数 128 まで)。次数 1 以下の頂点は取ると決め、次数最大の頂点で分岐する。
/// 最悪 O(N 1.381^N) だが、100 頂点ほどでも通ることがある。
pub fn maximum_independent_set<T: Copy, const D: bool>(g: &Graph<T, D>) -> Vec<usize> {
    struct St {
        n: usize,
        nbd: Vec<u128>,
        best: u32,
        res: u128,
    }
    impl St {
        fn dfs(&mut self, mut now: u128, mut rest: u128) {
            let mut p: Option<(usize, u32)> = None;
            loop {
                let mut upd = false;
                for v in 0..self.n {
                    if rest & (1 << v) == 0 {
                        continue;
                    }
                    let d = (self.nbd[v] & rest).count_ones();
                    if p.is_none_or(|q| d > q.1) {
                        p = Some((v, d));
                    }
                    if d <= 1 {
                        rest &= !(1u128 << v);
                        rest &= !self.nbd[v];
                        now |= 1u128 << v;
                        upd = true;
                    }
                }
                if !upd {
                    break;
                }
                p = None;
            }
            let (a, b) = (now.count_ones(), rest.count_ones());
            if a > self.best {
                self.best = a;
                self.res = now;
            }
            if b == 0 || a + b <= self.best {
                return;
            }
            let (v, d) = p.unwrap();
            rest &= !(1u128 << v);
            // 全部の次数が 2(閉路だけ)なら、v を取ると決めてよい
            if d >= 3 {
                self.dfs(now, rest);
            }
            self.dfs(now | 1u128 << v, rest & !self.nbd[v]);
        }
    }
    let n = g.n();
    assert!(n <= 128);
    let mut nbd = vec![0u128; n];
    for e in g.edges() {
        assert!(e.frm != e.to);
        nbd[e.frm] |= 1u128 << e.to;
        nbd[e.to] |= 1u128 << e.frm;
    }
    let mut st = St {
        n,
        nbd,
        best: 0,
        res: 0,
    };
    let all = if n == 128 { !0 } else { (1u128 << n) - 1 };
    st.dfs(0, all);
    (0..n).filter(|&v| st.res & (1 << v) != 0).collect()
}

/// 重みつき最大独立集合(半分全列挙、O(N 2^(N/2)))。重みは 0 以上。自己ループのある頂点は使えない頂点として扱う。
pub fn maximum_independent_set_weighted<T: Copy, const D: bool>(g: &Graph<T, D>, weight: &[i64]) -> Vec<usize> {
    const NG: i64 = -(1 << 60);
    let n = g.n();
    assert!(n <= 64 && weight.len() == n);
    let mut nbd = vec![0u64; n];
    for e in g.edges() {
        nbd[e.frm] |= 1u64 << e.to;
        nbd[e.to] |= 1u64 << e.frm;
    }
    let nl = n.div_ceil(2);
    let nr = n - nl;
    let build = |base: usize, cnt: usize| -> (Vec<u64>, Vec<i64>) {
        let (mut nb, mut wt) = (vec![0u64; 1 << cnt], vec![0i64; 1 << cnt]);
        for i in 0..cnt {
            for s in 0..1usize << i {
                nb[s | 1 << i] = nb[s] | nbd[base + i];
                wt[s | 1 << i] = wt[s] + weight[base + i];
            }
        }
        (nb, wt)
    };
    let (nbd_l, mut wt_l) = build(0, nl);
    let (nbd_r, mut wt_r) = build(nl, nr);
    for s in 0..1usize << nl {
        if nbd_l[s] & s as u64 != 0 {
            wt_l[s] = NG;
        }
    }
    for s in 0..1usize << nr {
        if (nbd_r[s] >> nl) & s as u64 != 0 {
            wt_r[s] = NG;
        }
    }
    // dp[t] = t の部分集合で最大の重み
    let mut dp = wt_r.clone();
    for i in 0..nr {
        for s in 0..1usize << nr {
            if s & (1 << i) == 0 {
                dp[s | 1 << i] = dp[s | 1 << i].max(dp[s]);
            }
        }
    }
    let full = (1usize << nr) - 1;
    // n <= 64 なので nl <= 32 で、64 ビット幅のシフトにはならない
    let hi = |x: u64| -> usize { (x >> nl) as usize };
    let (mut best, mut best_s) = (0i64, 0usize);
    for s in 0..1usize << nl {
        if wt_l[s] == NG {
            continue;
        }
        let v = wt_l[s] + dp[full & !hi(nbd_l[s])];
        if v > best {
            best = v;
            best_s = s;
        }
    }
    let s = best_s;
    let used = hi(nbd_l[s]);
    for t in 0..1usize << nr {
        if used & t == 0 && wt_r[t] != NG && wt_l[s] + wt_r[t] == best {
            return (0..nl)
                .filter(|&i| s & (1 << i) != 0)
                .chain((0..nr).filter(|&i| t & (1 << i) != 0).map(|i| nl + i))
                .collect();
        }
    }
    unreachable!()
}
// endregion

// region: AllCycleCommonVertices requires=Graph,FindCycle,Toposort
/// 有向グラフ(自己ループなし)で、「その頂点を消すと閉路が無くなる」頂点を昇順に全部返す。
/// 閉路が無いグラフでは空。つまり全部の閉路が共通して通る頂点。O(N + M)。
pub fn all_cycle_common_vertices<T: Copy>(g: &Graph<T, true>) -> Vec<usize> {
    let n = g.n();
    let mut scc = SccGraph::new(n);
    for e in g.edges() {
        scc.add_edge(e.frm, e.to);
    }
    // 大きさ 2 以上の強連結成分がちょうど 1 つのときだけ答えがある
    let big: Vec<Vec<usize>> = scc.scc().into_iter().filter(|c| c.len() >= 2).collect();
    if big.len() != 1 {
        return vec![];
    }
    let mut vs = big.into_iter().next().unwrap();
    vs.sort_unstable();
    let h = g.rearrange(&vs, false);
    let mut ans: Vec<usize> = all_cycle_common_vertices_sc(&h).into_iter().map(|x| vs[x]).collect();
    ans.sort_unstable();
    ans
}

/// 強連結なグラフ用。
fn all_cycle_common_vertices_sc<T: Copy>(g: &Graph<T, true>) -> Vec<usize> {
    const NIL: usize = usize::MAX;
    let n = g.n();
    if n == 1 {
        return vec![];
    }
    // 基準にする閉路 C。答えは C の上にある
    let cyc = find_cycle_directed(g).unwrap().0;
    let m = cyc.len();
    let mut idx = vec![NIL; n];
    for (i, &v) in cyc.iter().enumerate() {
        idx[v] = i;
    }
    let other: Vec<usize> = (0..n).filter(|&v| idx[v] == NIL).collect();
    if !other.is_empty() && toposort(&g.rearrange(&other, false)).is_none() {
        // C と頂点を共有しない閉路がある
        return vec![];
    }
    // C の s 番目から、C の外だけを通って C の t 番目へ行ける。その間(s, t の内側)の頂点は答えにならない
    let mut f = vec![0i64; n + 1];
    let mut arc = |s: usize, t: usize| {
        if s < t {
            f[s + 1] += 1;
            f[t] -= 1;
        } else {
            f[s + 1] += 1;
            f[m] -= 1;
            f[0] += 1;
            f[t] -= 1;
        }
    };
    // dp[v] = C の外の頂点 v から行ける C の位置のうち、最も先のもの。NIL - 1 は未計算
    const UNSET: usize = usize::MAX - 1;
    let mut dp = vec![UNSET; n];
    for s in 0..m {
        // s から見て何歩先か。行けない(NIL)は 0
        let eval = |i: usize| -> usize {
            if i == NIL {
                0
            } else if s < i {
                i - s
            } else {
                i + m - s
            }
        };
        let better = |cur: usize, i: usize| -> usize { if eval(cur) < eval(i) { i } else { cur } };
        let mut best = NIL;
        for e0 in &g[cyc[s]] {
            let start = e0.to;
            if idx[start] == NIL && dp[start] == UNSET {
                // 再帰の代わりにスタックで後行順にたどる
                let mut st = vec![(start, 0usize, NIL)];
                while let Some(top) = st.last_mut() {
                    let (v, ei) = (top.0, top.1);
                    if ei == g[v].len() {
                        let res = top.2;
                        dp[v] = res;
                        st.pop();
                        if let Some(par) = st.last_mut() {
                            par.2 = better(par.2, res);
                        }
                        continue;
                    }
                    top.1 += 1;
                    let to = g[v][ei].to;
                    if idx[to] != NIL {
                        top.2 = better(top.2, idx[to]);
                    } else if dp[to] != UNSET {
                        top.2 = better(top.2, dp[to]);
                    } else {
                        st.push((to, 0, NIL));
                    }
                }
            }
            let j = if idx[start] != NIL { idx[start] } else { dp[start] };
            best = better(best, j);
        }
        if best != NIL {
            arc(s, best);
        }
    }
    for i in 0..m {
        f[i + 1] += f[i];
    }
    let ans: Vec<usize> = (0..m).filter(|&i| f[i] == 0).map(|i| cyc[i]).collect();
    if ans.is_empty() {
        return vec![];
    }
    // 候補が 1 つでも本当に全閉路を切るなら、候補は全部そう
    let rest: Vec<usize> = (0..n).filter(|&v| v != ans[0]).collect();
    if toposort(&g.rearrange(&rest, false)).is_none() {
        return vec![];
    }
    ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::ModInt998244353 as Mint;

    fn rand_tree(n: usize, wmax: u64) -> Graph<i64, false> {
        let mut g = Graph::new(n);
        let mut es: Vec<(usize, usize)> = (1..n).map(|v| (rng(v as u64) as usize, v)).collect();
        // 頂点番号を混ぜる
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            perm.swap(i, rng(i as u64 + 1) as usize);
        }
        for e in &mut es {
            *e = (perm[e.0], perm[e.1]);
        }
        for &(a, b) in &es {
            g.add(a, b, 1 + rng(wmax) as i64);
        }
        g.build();
        g
    }

    /// root で根付けたときの v の部分木の頂点
    fn subtree(g: &Graph<i64, false>, v: usize, root: usize) -> Vec<usize> {
        let n = g.n();
        let mut par = vec![usize::MAX; n];
        let mut ord = vec![root];
        let mut i = 0;
        while i < ord.len() {
            let x = ord[i];
            i += 1;
            for e in &g[x] {
                if e.to != par[x] {
                    par[e.to] = x;
                    ord.push(e.to);
                }
            }
        }
        let mut res = vec![v];
        let mut i = 0;
        while i < res.len() {
            let x = res[i];
            i += 1;
            for e in &g[x] {
                if e.to != par[x] {
                    res.push(e.to);
                }
            }
        }
        res
    }

    #[test]
    fn subtree_diameter_matches_naive() {
        for _ in 0..200 {
            let n = 1 + rng(12) as usize;
            let g = rand_tree(n, 9);
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let sd = SubtreeDiameter::new(&tree);
            for root in 0..n {
                for v in 0..n {
                    let vs = subtree(&g, v, root);
                    let mut best = 0;
                    for &a in &vs {
                        for &b in &vs {
                            best = best.max(tree.dist_weighted(a, b));
                        }
                    }
                    let (a, b, d) = sd.get(&tree, v, root);
                    assert_eq!(d, best);
                    assert!(vs.contains(&a) && vs.contains(&b) && tree.dist_weighted(a, b) == d);
                }
            }
        }
    }

    /// 根付き木の標準形(括弧列)
    fn canon(g: &Graph<i64, false>, v: usize, p: usize) -> String {
        let mut ch: Vec<String> = g[v].iter().filter(|e| e.to != p).map(|e| canon(g, e.to, v)).collect();
        ch.sort();
        format!("({})", ch.concat())
    }

    #[test]
    fn subtree_hash_matches_canonical_form() {
        let mut seen: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        let mut rev: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
        for _ in 0..300 {
            let n = 1 + rng(9) as usize;
            let g = rand_tree(n, 1);
            let r0 = rng(n as u64) as usize;
            let tree = Tree::new(&g, r0);
            let sh = SubtreeHash::new(&tree);
            for root in 0..n {
                for v in 0..n {
                    // root で根付けたときの v の親
                    let p = if v == root {
                        usize::MAX
                    } else {
                        tree.jump(v, root, 1).unwrap()
                    };
                    let c = canon(&g, v, p);
                    let h = sh.get(&tree, v, root);
                    assert_eq!(*seen.entry(c.clone()).or_insert(h), h);
                    assert_eq!(*rev.entry(h).or_insert(c.clone()), c);
                }
            }
        }
    }

    #[test]
    fn o_nk_rerooting_matches_naive() {
        // v を含む、頂点数ちょうど K の連結な部分木の個数
        for _ in 0..300 {
            let n = 1 + rng(10) as usize;
            let g = rand_tree(n, 1);
            let k = 1 + rng(n as u64 + 1) as usize;
            let at = |a: &OffsetVec<Mint>, i: usize| a.get(i).copied().unwrap_or(Mint::new(0));
            let res: Vec<Mint> = o_nk_rerooting_tree_dp(
                &g,
                k,
                |a, b, l, r| {
                    let mut c = OffsetVec::new(l, r, Mint::new(0));
                    for i in a.l()..a.r() {
                        for j in b.l()..b.r() {
                            if l <= i + j && i + j < r {
                                let v = at(&c, i + j) + at(a, i) * at(b, j);
                                c.set(i + j, v);
                            }
                        }
                    }
                    c
                },
                |a, _v, l, r| {
                    let mut c = OffsetVec::new(l, r, Mint::new(0));
                    for i in l.max(1)..r {
                        c.set(i, at(a, i - 1));
                    }
                    c
                },
                |a, _v, _p, l, r| {
                    let mut c = OffsetVec::new(l, r, Mint::new(0));
                    for i in l..r {
                        c.set(i, if i == 0 { Mint::new(1) } else { at(a, i) });
                    }
                    c
                },
                |a, _v| at(a, k - 1),
                Mint::new(1),
            );
            // 連結な部分集合を全列挙
            let mut want = vec![0u32; n];
            for mask in 1usize..1 << n {
                if mask.count_ones() as usize != k {
                    continue;
                }
                let s = mask.trailing_zeros() as usize;
                let mut seen = 1usize << s;
                let mut st = vec![s];
                while let Some(x) = st.pop() {
                    for e in &g[x] {
                        if mask & (1 << e.to) != 0 && seen & (1 << e.to) == 0 {
                            seen |= 1 << e.to;
                            st.push(e.to);
                        }
                    }
                }
                if seen == mask {
                    for v in 0..n {
                        if mask & (1 << v) != 0 {
                            want[v] += 1;
                        }
                    }
                }
            }
            assert_eq!(res.iter().map(|x| x.val()).collect::<Vec<_>>(), want);
        }
    }

    #[test]
    fn optimal_product_matches_naive() {
        // (0 の個数, 1 の個数, 転倒数)。転倒数を最小にする(AGC 023 F)
        struct Inv;
        impl Monoid for Inv {
            type S = (i64, i64, i64);
            fn identity() -> Self::S {
                (0, 0, 0)
            }
            fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
                (a.0 + b.0, a.1 + b.1, a.2 + b.2 + a.1 * b.0)
            }
        }
        for _ in 0..500 {
            let n = 1 + rng(7) as usize;
            let g = rand_tree(n, 1);
            let root = rng(n as u64) as usize;
            let tree = Tree::new(&g, root);
            let bits: Vec<i64> = (0..n).map(|_| rng(2) as i64).collect();
            let a: Vec<(i64, i64, i64)> = bits.iter().map(|&b| (1 - b, b, 0)).collect();
            let (ord, prod) = optimal_product_on_tree::<i64, Inv>(&tree, a.clone(), |x, y| x.1 * y.0 < y.1 * x.0);
            // 順番が正しいこと
            let mut pos = vec![0; n];
            for (i, &v) in ord.iter().enumerate() {
                pos[v] = i;
            }
            let mut sorted = ord.clone();
            sorted.sort();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>());
            for v in 0..n {
                if let Some(p) = tree.parent[v] {
                    assert!(pos[p] < pos[v]);
                }
            }
            let inv_of = |ord: &[usize]| {
                ord.iter()
                    .fold(Inv::identity(), |acc, &v| Inv::binary_operation(&acc, &a[v]))
                    .2
            };
            assert_eq!(inv_of(&ord), prod.2);
            // 全部のトポロジカル順
            let mut best = i64::MAX;
            let mut cur = vec![];
            let mut used = vec![false; n];
            fn rec(
                n: usize,
                tree: &Tree<i64>,
                cur: &mut Vec<usize>,
                used: &mut Vec<bool>,
                f: &mut dyn FnMut(&[usize]),
            ) {
                if cur.len() == n {
                    f(cur);
                    return;
                }
                for v in 0..n {
                    if !used[v] && tree.parent[v].is_none_or(|p| used[p]) {
                        used[v] = true;
                        cur.push(v);
                        rec(n, tree, cur, used, f);
                        cur.pop();
                        used[v] = false;
                    }
                }
            }
            rec(n, &tree, &mut cur, &mut used, &mut |o| best = best.min(inv_of(o)));
            assert_eq!(prod.2, best);
        }
    }

    #[test]
    fn maximum_independent_set_matches_naive() {
        for _ in 0..500 {
            let n = rng(13) as usize;
            let mut g: Graph<i64, false> = Graph::new(n);
            let mut adj = vec![0usize; n];
            for _ in 0..rng(25) {
                let (a, b) = (rng(n.max(1) as u64) as usize, rng(n.max(1) as u64) as usize);
                if n > 0 && a != b {
                    g.add(a, b, 1);
                    adj[a] |= 1 << b;
                    adj[b] |= 1 << a;
                }
            }
            g.build();
            let w: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let indep = |mask: usize| (0..n).all(|v| mask & (1 << v) == 0 || adj[v] & mask == 0);
            let (mut best, mut best_w) = (0, 0);
            for mask in 0..1usize << n {
                if indep(mask) {
                    best = best.max(mask.count_ones() as usize);
                    best_w = best_w.max((0..n).filter(|&v| mask & (1 << v) != 0).map(|v| w[v]).sum::<i64>());
                }
            }
            let res = maximum_independent_set(&g);
            assert!(res.len() == best && indep(res.iter().fold(0, |m, &v| m | 1 << v)));
            let res = maximum_independent_set_weighted(&g, &w);
            assert!(indep(res.iter().fold(0, |m, &v| m | 1 << v)));
            assert_eq!(res.iter().map(|&v| w[v]).sum::<i64>(), best_w);
        }
    }

    #[test]
    fn all_cycle_common_vertices_matches_naive() {
        for _ in 0..3000 {
            let n = 1 + rng(8) as usize;
            let mut g: Graph<i64, true> = Graph::new(n);
            for _ in 0..rng(14) {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                if a != b {
                    g.add(a, b, 1);
                }
            }
            g.build();
            let is_dag = |skip: usize| -> bool {
                let mut indeg = vec![0; n];
                for e in g.edges() {
                    if e.frm != skip && e.to != skip {
                        indeg[e.to] += 1;
                    }
                }
                let mut st: Vec<usize> = (0..n).filter(|&v| v != skip && indeg[v] == 0).collect();
                let mut cnt = 0;
                while let Some(v) = st.pop() {
                    cnt += 1;
                    for e in &g[v] {
                        if e.to != skip {
                            indeg[e.to] -= 1;
                            if indeg[e.to] == 0 {
                                st.push(e.to);
                            }
                        }
                    }
                }
                cnt == n - usize::from(skip < n)
            };
            let want: Vec<usize> = if is_dag(usize::MAX) {
                vec![]
            } else {
                (0..n).filter(|&v| is_dag(v)).collect()
            };
            assert_eq!(all_cycle_common_vertices(&g), want);
        }
    }
}
