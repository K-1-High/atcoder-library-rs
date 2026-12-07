//! 移植元: https://maspypy.github.io/library/graph/planar_graph.hpp
//! ほか outerplanar.hpp, series_parallel.hpp, tutte_polynomial.hpp,
//! characteristic_poly_of_tree_adjacency_matrix.hpp, tree_walk_generating_function.hpp,
//! annulus_walk_generating_function.hpp

use crate::geo::basic::{Point, angle_sort};
use crate::graph::base::Graph;
use crate::graph::ds1::StaticTopTree;
use crate::graph::tree::Tree;
use crate::poly::fps::{fact_table, poly_taylor_shift};
use crate::poly::misc::convolution_all;
use crate::poly::ntt::convolution;
use crate::setfunc::sps::sps_exp;
use ac_library::{Dsu, Modulus, StaticModInt};
use std::collections::{BTreeMap, BTreeSet};

// region: PlanarGraph requires=Graph,AngleSort
/// 平面に描いた連結な平面グラフ(辺は線分で、交わらない)。面を列挙する。
/// 無向辺 k は有向辺 2k(a → b)と 2k + 1(b → a)になる。面 0 が外側の面。頂点数は 2 以上。
pub struct PlanarGraph {
    pub nv: usize,
    pub ne: usize,
    pub nf: usize,
    pub g: Graph<i64, true>,
    pub point: Vec<Point>,
    /// 有向辺の左にある面
    pub left_face: Vec<usize>,
    /// 面を反時計回りにまわるときの、次の有向辺
    pub nxt_edge: Vec<usize>,
    /// 面ごとの、最初の有向辺
    pub first_edge: Vec<usize>,
}

impl PlanarGraph {
    pub fn new(point: Vec<Point>) -> Self {
        let n = point.len();
        assert!(n > 1);
        PlanarGraph {
            nv: n,
            ne: 0,
            nf: 0,
            g: Graph::new(n),
            point,
            left_face: vec![],
            nxt_edge: vec![],
            first_edge: vec![],
        }
    }

    pub fn add(&mut self, a: usize, b: usize) {
        self.g.add(a, b, 1);
        self.g.add(b, a, 1);
    }

    pub fn build(&mut self) {
        const NIL: usize = usize::MAX;
        self.g.build();
        let m = self.g.m();
        self.ne = m / 2;
        self.nxt_edge = vec![NIL; m];
        self.left_face = vec![NIL; m];
        let (mut v0, mut e0) = (0, 0);
        for v in 0..self.nv {
            if self.point[v] < self.point[v0] {
                v0 = v;
            }
        }
        for v in 0..self.nv {
            let eid: Vec<usize> = self.g[v].iter().map(|e| e.id).collect();
            let dir: Vec<Point> = self.g[v].iter().map(|e| self.point[e.to] - self.point[e.frm]).collect();
            let ord = angle_sort(&dir);
            assert!(!ord.is_empty());
            // v に入ってきた辺の次は、偏角順で 1 つ手前の辺
            for k in 0..ord.len() {
                let i = eid[ord[(k + ord.len() - 1) % ord.len()]];
                let j = eid[ord[k]];
                self.nxt_edge[j ^ 1] = i;
            }
            if v == v0 {
                // 一番左下の頂点から見て偏角最小の辺の逆向きは、外側の面を左に見る
                e0 = eid[ord[0]] ^ 1;
            }
        }
        for e in std::iter::once(e0).chain(0..m) {
            if self.left_face[e] != NIL {
                continue;
            }
            let p = self.first_edge.len();
            self.first_edge.push(e);
            let mut x = e;
            while self.left_face[x] == NIL {
                self.left_face[x] = p;
                x = self.nxt_edge[x];
            }
        }
        self.nf = self.first_edge.len();
        assert!(self.nv + self.nf == self.ne + 2, "連結な平面グラフであること");
    }

    /// 面 fid の (頂点列, 有向辺の列)。頂点列は最初の頂点に戻るところまで入る。
    pub fn get_face_data(&self, fid: usize) -> (Vec<usize>, Vec<usize>) {
        let mut eid = vec![self.first_edge[fid]];
        loop {
            let e = self.nxt_edge[*eid.last().unwrap()];
            if e == self.first_edge[fid] {
                break;
            }
            eid.push(e);
        }
        let mut vid: Vec<usize> = eid.iter().map(|&e| self.g.edges()[e].frm).collect();
        vid.push(vid[0]);
        (vid, eid)
    }
}
// endregion

// region: Outerplanar requires=Graph
/// `cycle` の順に頂点を円周に並べたとき、弦が交わらないか(外平面的な描き方になっているか)。
/// 頂点数 3 以上の単純グラフで、`cycle` は全頂点を 1 回ずつ含むこと。
pub fn check_outerplanar<T: Copy>(cycle: &[usize], g: &Graph<T, false>) -> bool {
    let n = g.n();
    if n != cycle.len() {
        return false;
    }
    let h = g.rearrange(cycle, false);
    let mut lr: Vec<(usize, usize)> = vec![];
    for e in h.edges() {
        let (a, b) = (e.frm.min(e.to), e.frm.max(e.to));
        if b != a + 1 && !(a == 0 && b == n - 1) {
            lr.push((a, b));
        }
    }
    // 左端の昇順、同じなら右端の降順に見て、入れ子になっているか
    lr.sort_by(|x, y| x.0.cmp(&y.0).then(y.1.cmp(&x.1)));
    let mut st: Vec<usize> = vec![];
    for (l, r) in lr {
        while st.last().is_some_and(|&x| x <= l) {
            st.pop();
        }
        if st.last().is_some_and(|&x| l < x && x < r) {
            return false;
        }
        st.push(r);
    }
    true
}

/// 二重連結な外平面グラフ(単純、頂点数 3 以上)のハミルトン閉路(外周)を求める。頂点 0 から始まる頂点列。
/// 次数 2 の頂点を取り除いて隣どうしをつなぐ、を繰り返す。途中で行き詰まれば `None`。
pub fn hamiltonian_cycle_outerplanar<T: Copy>(g: &Graph<T, false>) -> Option<Vec<usize>> {
    const NIL: usize = usize::MAX;
    let n = g.n();
    assert!(n >= 3);
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for e in g.edges() {
        adj[e.frm].insert(e.to);
        adj[e.to].insert(e.frm);
    }
    let mut exist = vec![true; n];
    let mut que: Vec<usize> = (0..n).filter(|&v| adj[v].len() == 2).collect();
    let mut history = vec![];
    let mut rest = n;
    while rest > 2 {
        let x = que.pop()?;
        if !exist[x] || adj[x].len() != 2 {
            continue;
        }
        let mut it = adj[x].iter();
        let (a, b) = (*it.next().unwrap(), *it.next().unwrap());
        if a == x || b == x {
            return None;
        }
        history.push((x, a, b));
        adj[x].clear();
        exist[x] = false;
        rest -= 1;
        adj[a].remove(&x);
        adj[b].remove(&x);
        adj[a].insert(b);
        adj[b].insert(a);
        que.push(a);
        que.push(b);
    }
    let mut last = (0..n).filter(|&v| exist[v]);
    let (u, v) = (last.next().unwrap(), last.next().unwrap());
    let mut nxt = vec![NIL; n];
    nxt[u] = v;
    nxt[v] = u;
    // 取り除いた順の逆に、a - b の間へ戻していく
    while let Some((x, a, b)) = history.pop() {
        let (a, b) = if nxt[a] == b { (a, b) } else { (b, a) };
        if nxt[a] != b {
            return None;
        }
        nxt[a] = x;
        nxt[x] = b;
    }
    let mut vs = vec![0];
    for _ in 1..n {
        let x = nxt[*vs.last().unwrap()];
        if x == NIL || x == 0 {
            return None;
        }
        vs.push(x);
    }
    Some(vs)
}
// endregion

// region: SeriesParallel
/// 直並列グラフの分解木のノードの種類。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpType {
    /// 元のグラフの辺
    Edge,
    /// 直列: 子を s から t へ順につないだもの
    Series,
    /// 並列: 子が全部 s と t を結ぶ
    Parallel,
}

#[derive(Clone, Debug)]
pub struct SpNode {
    pub s: usize,
    pub t: usize,
    pub ty: SpType,
    pub ch: Vec<usize>,
}

/// 2 端子の直並列グラフの判定と分解。「次数 2 の頂点を消して 2 辺を 1 辺にする(直列)」
/// 「同じ 2 頂点を結ぶ辺をまとめる(並列)」を繰り返して、辺 1 本 (S, T) にできるかを調べる。
/// 成功すると `nodes[root]` を根とする分解木ができる。最初の M 個のノードが元の辺。
/// 親と子は種類が違う(同じ種類はまとめてある)。直列の子は s から t への順に並ぶ。
pub struct SeriesParallel {
    pub nodes: Vec<SpNode>,
    pub root: Option<usize>,
    deg: Vec<usize>,
    active: Vec<bool>,
    p_to_e: BTreeMap<(usize, usize), Vec<usize>>,
    v_to_e: Vec<Vec<usize>>,
    que_p: Vec<(usize, usize)>,
    que_s: Vec<usize>,
}

impl SeriesParallel {
    pub fn new(n: usize, edges: &[(usize, usize)]) -> Self {
        let mut s = SeriesParallel {
            nodes: vec![],
            root: None,
            deg: vec![0; n],
            active: vec![],
            p_to_e: BTreeMap::new(),
            v_to_e: vec![vec![]; n],
            que_p: vec![],
            que_s: vec![],
        };
        for &(a, b) in edges {
            s.add_node(a, b, SpType::Edge, vec![]);
        }
        s
    }

    fn add_node(&mut self, s: usize, t: usize, ty: SpType, mut ch: Vec<usize>) {
        let (s, t) = if s > t {
            ch.reverse();
            (t, s)
        } else {
            (s, t)
        };
        let idx = self.nodes.len();
        self.nodes.push(SpNode { s, t, ty, ch });
        self.active.push(true);
        let list = self.p_to_e.entry((s, t)).or_default();
        list.push(idx);
        if list.len() >= 2 {
            self.que_p.push((s, t));
        }
        self.v_to_e[s].push(idx);
        self.v_to_e[t].push(idx);
        self.deg[s] += 1;
        self.deg[t] += 1;
        if self.deg[s] == 2 {
            self.que_s.push(s);
        }
        if self.deg[t] == 2 {
            self.que_s.push(t);
        }
    }

    fn deactivate(&mut self, k: usize) {
        self.deg[self.nodes[k].s] -= 1;
        self.deg[self.nodes[k].t] -= 1;
        self.active[k] = false;
    }

    /// s から始まる向きにそろえる。
    fn orient(&mut self, i: usize, s: usize) {
        let nd = &mut self.nodes[i];
        if nd.s != s {
            std::mem::swap(&mut nd.s, &mut nd.t);
            nd.ch.reverse();
        }
        assert!(nd.s == s);
    }

    /// 端子 s0, t0 の直並列グラフなら分解木を作って true。1 回だけ呼べる。
    pub fn build(&mut self, s0: usize, t0: usize) -> bool {
        assert!(s0 != t0);
        if self.deg[s0] == 0 || self.deg[t0] == 0 {
            return false;
        }
        loop {
            if let Some(v) = self.que_s.pop() {
                if v == s0 || v == t0 || self.deg[v] != 2 {
                    continue;
                }
                let act: Vec<usize> = self.v_to_e[v].iter().copied().filter(|&i| self.active[i]).collect();
                let (a, b) = (act[0], act[1]);
                let s = self.nodes[a].s + self.nodes[a].t - v;
                let t = self.nodes[b].s + self.nodes[b].t - v;
                if s == t {
                    return false;
                }
                self.deactivate(a);
                self.deactivate(b);
                // a は s - v、b は v - t。子の向きはあとでそろえる
                self.add_node(s, t, SpType::Series, vec![a, b]);
                continue;
            }
            if let Some(k) = self.que_p.pop() {
                let es = self.p_to_e.get(&k).cloned().unwrap_or_default();
                if es.len() <= 1 {
                    continue;
                }
                self.p_to_e.insert(k, vec![]);
                for &i in &es {
                    self.deactivate(i);
                }
                self.add_node(k.0, k.1, SpType::Parallel, es);
                continue;
            }
            break;
        }
        let total = self.nodes.len();
        if (0..total - 1).any(|i| self.active[i]) {
            return false;
        }
        let last = &self.nodes[total - 1];
        if (last.s.min(last.t), last.s.max(last.t)) != (s0.min(t0), s0.max(t0)) {
            return false;
        }
        // 向きをそろえ、同じ種類の子をまとめる
        let mut vis = vec![false; total];
        let mut st = vec![(total - 1, s0)];
        while let Some((i, s)) = st.pop() {
            vis[i] = true;
            self.orient(i, s);
            let ty = self.nodes[i].ty;
            if ty == SpType::Edge {
                continue;
            }
            // i の下にある、i と種類の違う最初のノードを、順番を保って集める
            let mut ch = vec![];
            let mut work = vec![(i, s)];
            while let Some((j, sj)) = work.pop() {
                self.orient(j, sj);
                if j != i && self.nodes[j].ty != ty {
                    ch.push(j);
                    continue;
                }
                let mut v = sj;
                let mut items = vec![];
                for &k in &self.nodes[j].ch {
                    items.push((k, v));
                    if ty == SpType::Series {
                        v = self.nodes[k].s + self.nodes[k].t - v;
                    }
                }
                work.extend(items.into_iter().rev());
            }
            let mut v = s;
            for &c in &ch {
                st.push((c, v));
                if ty == SpType::Series {
                    v = self.nodes[c].t;
                }
            }
            self.nodes[i].ch = ch;
        }
        // まとめられて使われなくなったノードを詰める
        let mut new_idx = vec![usize::MAX; total];
        let mut kept = vec![];
        for i in 0..total {
            if vis[i] {
                new_idx[i] = kept.len();
                kept.push(self.nodes[i].clone());
            }
        }
        for nd in &mut kept {
            for j in &mut nd.ch {
                *j = new_idx[*j];
            }
        }
        self.root = Some(kept.len() - 1);
        self.nodes = kept;
        true
    }
}
// endregion

// region: TuttePolynomial requires=Graph,Sps
/// Tutte 多項式 T(x, y) = Σ_{A ⊆ E} (x - 1)^{k(A) - k(E)} (y - 1)^{k(A) + |A| - |V|} の値(k は連結成分数)。
/// 単純グラフで、頂点数は K - 1 以下(K は集合冪級数の const 引数)。O(2^N N^2)。
/// T(1, 1) = 全域木の個数、T(2, 1) = 森の個数、T(1, 2) = 連結な全域部分グラフの個数。彩色多項式や信頼度多項式もここから出る。
pub fn tutte_polynomial_eval<T: Copy, M: Modulus, const K: usize>(
    g: &Graph<T, false>,
    x: StaticModInt<M>,
    y: StaticModInt<M>,
) -> StaticModInt<M> {
    let n = g.n();
    let mut uf = Dsu::new(n);
    for e in g.edges() {
        uf.merge(e.frm, e.to);
    }
    let mut ans = StaticModInt::new(1);
    for mut vs in uf.groups() {
        vs.sort_unstable();
        ans *= tutte_polynomial_eval_connected::<T, M, K>(&g.rearrange(&vs, false), x, y);
    }
    ans
}

fn tutte_polynomial_eval_connected<T: Copy, M: Modulus, const K: usize>(
    g: &Graph<T, false>,
    x: StaticModInt<M>,
    y: StaticModInt<M>,
) -> StaticModInt<M> {
    type Mint<M> = StaticModInt<M>;
    let n = g.n();
    let (x, y) = (x - Mint::<M>::new(1), y - Mint::<M>::new(1));
    let mut bin = vec![vec![Mint::<M>::new(0); n + 2]; n + 2];
    bin[0][0] = Mint::<M>::new(1);
    for i in 0..=n {
        for j in 0..=i {
            let v = bin[i][j];
            bin[i + 1][j] += v;
            bin[i + 1][j + 1] += v;
        }
    }
    // wt[c] = 「新しい頂点から、すでにある連結な塊へ c 本の辺が出ているとき、1 本以上選ぶ選び方」に y^(本数 - 1) を掛けた和
    let mut wt = vec![Mint::<M>::new(0); n + 1];
    for c in 1..=n {
        let mut pw = Mint::<M>::new(1);
        for k in 1..=c {
            wt[c] += bin[c][k] * pw;
            pw *= y;
        }
    }
    // f[S] = S を連結に張る辺集合についての y^(閉路の数) の和。頂点を 1 つずつ足す
    let mut f = vec![Mint::<M>::new(0); 1 << n];
    for v in 0..n {
        let mut nbd = 0usize;
        for e in &g[v] {
            nbd |= 1 << e.to;
        }
        let h: Vec<Mint<M>> = (0..1usize << v)
            .map(|s| f[s] * wt[(s & nbd).count_ones() as usize])
            .collect();
        let h = sps_exp::<Mint<M>, K>(&h, Mint::<M>::new(1));
        f[1 << v..2 << v].copy_from_slice(&h);
    }
    let last = *f.last().unwrap();
    if x.val() == 0 {
        return last;
    }
    // 連結成分が c 個なら x^(c - 1) を掛ける
    for v in f.iter_mut() {
        *v *= x;
    }
    f[0] = Mint::<M>::new(0);
    let f = sps_exp::<Mint<M>, K>(&f, Mint::<M>::new(1));
    *f.last().unwrap() * x.inv()
}
// endregion

// region: TreeAdjacencyCharPoly requires=StaticTopTree,Ntt,Graph
type TacData<M> = [[Vec<StaticModInt<M>>; 2]; 2];

fn tac_add<M: Modulus>(f: &mut Vec<StaticModInt<M>>, g: Vec<StaticModInt<M>>) {
    if f.len() < g.len() {
        f.resize(g.len(), StaticModInt::new(0));
    }
    for (i, x) in g.into_iter().enumerate() {
        f[i] += x;
    }
}

/// 木の(重みつき)隣接行列 A について det(I - xA) の係数を求める(特性多項式を逆順にしたもの)。O(N log^2 N)。
/// `weight(i, j)` は A[i][j]。`allow_loop` なら対角成分 `weight(i, i)` も使う。
/// 行列式の展開で、木では長さ 3 以上の閉路が無いので、不動点と互換(辺の往復)だけが残る。それを top tree の上で畳み込む。
pub fn characteristic_poly_of_tree_adjacency_matrix<T, M: Modulus>(
    g: &Graph<T, false>,
    weight: impl Fn(usize, usize) -> StaticModInt<M>,
    allow_loop: bool,
) -> Vec<StaticModInt<M>>
where
    T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
{
    let zero = StaticModInt::<M>::new(0);
    let one = StaticModInt::<M>::new(1);
    let n = g.n();
    let tree = Tree::new(g, 0);
    let stt = StaticTopTree::new(&tree);
    // [上端が使われたか][下端が使われたか]。ループなしなら x^2 を 1 つの変数と見て次数を半分にする
    let single = |v: usize| -> TacData<M> {
        let mut x: TacData<M> = Default::default();
        x[0][0] = vec![one];
        x[0][1] = if allow_loop {
            vec![one, -weight(v, v)]
        } else {
            vec![one]
        };
        if let Some(p) = tree.parent[v] {
            let wt = weight(p, v) * weight(v, p);
            x[1][1] = if allow_loop {
                vec![zero, zero, -wt]
            } else {
                vec![zero, -wt]
            };
        }
        x
    };
    let rake = |l: &TacData<M>, r: &TacData<M>| -> TacData<M> {
        let mut z: TacData<M> = Default::default();
        tac_add(&mut z[0][0], convolution(&l[0][0], &r[0][1]));
        tac_add(&mut z[0][1], convolution(&l[0][1], &r[0][1]));
        tac_add(&mut z[1][0], convolution(&l[0][0], &r[1][1]));
        tac_add(&mut z[1][1], convolution(&l[0][1], &r[1][1]));
        tac_add(&mut z[1][0], convolution(&l[1][0], &r[0][1]));
        tac_add(&mut z[1][1], convolution(&l[1][1], &r[0][1]));
        z
    };
    let compress = |l: &TacData<M>, r: &TacData<M>| -> TacData<M> {
        let mut z: TacData<M> = Default::default();
        for p in 0..2 {
            for q in 0..2 {
                for rr in 0..2 {
                    tac_add(&mut z[p][rr], convolution(&l[p][q], &r[1 - q][rr]));
                }
            }
        }
        z
    };
    let dp = stt.tree_dp(single, rake, compress);
    let x = &dp.last().unwrap()[0][1];
    let mut ans = vec![zero; n + 1];
    for (i, &c) in x.iter().enumerate() {
        let k = if allow_loop { i } else { 2 * i };
        if k <= n {
            ans[k] += c;
        }
    }
    ans
}
// endregion

// region: TreeWalkGeneratingFunction requires=TreeAdjacencyCharPoly,ConvolutionAll
/// 木の上の歩道の母関数。重みつき隣接行列 A について、(A^k)[s][t] = [x^k] P(x) / Q(x) となる多項式 (P, Q) を返す。
/// Q = det(I - xA)。P は、s - t のパスの重みの積 × x^(長さ) × (パスを取り除いた残りの森の det(I - xA))。
pub fn tree_walk_generating_function<T, M: Modulus>(
    g: &Graph<T, false>,
    s: usize,
    t: usize,
    weight: impl Fn(usize, usize) -> StaticModInt<M>,
    allow_loop: bool,
) -> (Vec<StaticModInt<M>>, Vec<StaticModInt<M>>)
where
    T: Copy + Default + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
{
    let n = g.n();
    let q = characteristic_poly_of_tree_adjacency_matrix(g, &weight, allow_loop);
    let tree = Tree::new(g, s);
    let path = tree.restore_path(s, t);
    let mut on_path = vec![false; n];
    let mut coef = StaticModInt::<M>::new(1);
    for (i, &v) in path.iter().enumerate() {
        on_path[v] = true;
        if i > 0 {
            coef *= weight(path[i - 1], v);
        }
    }
    let m = path.len() - 1;
    let mut uf = Dsu::new(n);
    for e in g.edges() {
        if !on_path[e.frm] && !on_path[e.to] {
            uf.merge(e.frm, e.to);
        }
    }
    let mut polys = vec![];
    for mut vs in uf.groups() {
        if on_path[vs[0]] {
            continue;
        }
        vs.sort_unstable();
        let h = g.rearrange(&vs, false);
        polys.push(characteristic_poly_of_tree_adjacency_matrix(
            &h,
            |i, j| weight(vs[i], vs[j]),
            allow_loop,
        ));
    }
    let b = convolution_all(polys);
    let mut p = vec![StaticModInt::<M>::new(0); b.len() + m];
    for (i, &x) in b.iter().enumerate() {
        p[m + i] = coef * x;
    }
    (p, q)
}
// endregion

// region: AnnulusWalkGeneratingFunction requires=Fps
/// 長さ n の輪(頂点 i は i ± 1 と隣り合う)の上の歩道の母関数。s から t へ k 歩で行く方法の数が
/// [x^k] P(x) / Q(x) となる (P, Q) を返す。`stay` は「その場にとどまる」1 歩の重み(0 なら移動だけ)。
/// stay = 0 なら O(n)、そうでなければ O(n log n)。
pub fn annulus_walk_generating_function<M: Modulus>(
    n: usize,
    s: usize,
    t: usize,
    stay: StaticModInt<M>,
) -> (Vec<StaticModInt<M>>, Vec<StaticModInt<M>>) {
    type Mint<M> = StaticModInt<M>;
    let k = (t + n - s % n) % n;
    let (fact, ifact) = fact_table::<M>(n + 1);
    // 道(m 頂点)の det(I - xA): Σ (-1)^j C(m - j, j) x^(2j)
    let get_d = |m: i64| -> Vec<Mint<M>> {
        if m < 0 {
            return vec![Mint::<M>::new(0)];
        }
        let m = m as usize;
        let mut f = vec![Mint::<M>::new(0); m + 1];
        let mut j = 0;
        while 2 * j <= m {
            let c = fact[m - j] * ifact[j] * ifact[m - 2 * j];
            f[2 * j] = if j & 1 == 1 { -c } else { c };
            j += 1;
        }
        f
    };
    let (mut p, mut q) = (vec![Mint::<M>::new(0); n], vec![Mint::<M>::new(0); n + 1]);
    let add = |f: &mut Vec<Mint<M>>, g: Vec<Mint<M>>, shift: usize, coef: Mint<M>| {
        for (i, &x) in g.iter().enumerate() {
            if i + shift >= f.len() {
                break;
            }
            f[i + shift] += coef * x;
        }
    };
    let one = Mint::<M>::new(1);
    let (ni, ki) = (n as i64, k as i64);
    add(&mut p, get_d(ni - ki - 1), k, one);
    add(&mut p, get_d(ki - 1), n - k, one);
    add(&mut q, get_d(ni), 0, one);
    add(&mut q, get_d(ni - 2), 2, -one);
    q[n] -= Mint::<M>::new(2);
    if stay.val() != 0 {
        // x を x / (1 - stay x) に置き換える(分母を払った形)
        for f in [&mut p, &mut q] {
            f.reverse();
            *f = poly_taylor_shift(f, -stay);
            f.reverse();
        }
    }
    (p, q)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353, ModInt998244353 as Mint};

    #[test]
    fn planar_graph_faces() {
        for _ in 0..200 {
            // 格子と、マスごとに引くかもしれない対角線
            let (h, w) = (1 + rng(4) as usize, 1 + rng(4) as usize);
            if h * w == 1 {
                continue;
            }
            let id = |x: usize, y: usize| x * w + y;
            // 点を少しゆがめる(凸な四角形のまま)
            let pts: Vec<Point> = (0..h * w)
                .map(|i| Point::new(10 * (i / w) as i64 + rng(3) as i64, 10 * (i % w) as i64 + rng(3) as i64))
                .collect();
            let mut pg = PlanarGraph::new(pts.clone());
            let mut ne = 0;
            for x in 0..h {
                for y in 0..w {
                    if x + 1 < h {
                        pg.add(id(x, y), id(x + 1, y));
                        ne += 1;
                    }
                    if y + 1 < w {
                        pg.add(id(x, y), id(x, y + 1));
                        ne += 1;
                    }
                    if x + 1 < h && y + 1 < w && rng(2) == 0 {
                        if rng(2) == 0 {
                            pg.add(id(x, y), id(x + 1, y + 1));
                        } else {
                            pg.add(id(x + 1, y), id(x, y + 1));
                        }
                        ne += 1;
                    }
                }
            }
            pg.build();
            assert_eq!((pg.ne, pg.nf), (ne, ne + 2 - h * w));
            // 面の符号つき面積: 外側の面だけ負で、内側の和と打ち消し合う
            let mut total = 0;
            let mut seen = vec![false; 2 * ne];
            for f in 0..pg.nf {
                let (vs, es) = pg.get_face_data(f);
                assert_eq!(vs.len(), es.len() + 1);
                let mut area2 = 0;
                for (i, &e) in es.iter().enumerate() {
                    assert!(!seen[e] && pg.left_face[e] == f);
                    seen[e] = true;
                    let ed = pg.g.edges()[e];
                    assert_eq!((ed.frm, ed.to), (vs[i], vs[i + 1]));
                    area2 += pts[vs[i]].det(pts[vs[i + 1]]);
                }
                if pg.nf > 1 {
                    assert_eq!(area2 < 0, f == 0, "外側の面だけ時計回り");
                    assert!(area2 != 0);
                }
                total += area2;
            }
            assert!(seen.iter().all(|&b| b));
            assert_eq!(total, 0);
        }
    }

    #[test]
    fn outerplanar_matches_naive() {
        for _ in 0..500 {
            let n = 3 + rng(9) as usize;
            // 多角形と、交わらない弦をランダムに
            let mut chords: Vec<(usize, usize)> = vec![];
            for _ in 0..rng(12) {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let (a, b) = (a.min(b), a.max(b));
                if b - a < 2 || (a == 0 && b == n - 1) || chords.contains(&(a, b)) {
                    continue;
                }
                let cross = |&(c, d): &(usize, usize)| (a < c && c < b && b < d) || (c < a && a < d && d < b);
                if !chords.iter().any(cross) {
                    chords.push((a, b));
                }
            }
            let mut perm: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                perm.swap(i, rng(i as u64 + 1) as usize);
            }
            let mut g: Graph<i64, false> = Graph::new(n);
            for i in 0..n {
                g.add(perm[i], perm[(i + 1) % n], 1);
            }
            for &(a, b) in &chords {
                g.add(perm[a], perm[b], 1);
            }
            g.build();
            assert!(check_outerplanar(&perm, &g));
            let cyc = hamiltonian_cycle_outerplanar(&g).unwrap();
            assert_eq!(cyc[0], 0);
            let mut sorted = cyc.clone();
            sorted.sort();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>());
            // 外周は一通りなので、向きを除いて perm と同じ巡回列
            let pos = perm.iter().position(|&v| v == 0).unwrap();
            let fwd: Vec<usize> = (0..n).map(|i| perm[(pos + i) % n]).collect();
            let bwd: Vec<usize> = (0..n).map(|i| perm[(pos + n - i) % n]).collect();
            assert!(cyc == fwd || cyc == bwd);
            assert!(check_outerplanar(&cyc, &g));
            // 交わる弦を足すと false
            if n >= 4 {
                let (a, c) = (rng(n as u64 - 3) as usize, 0);
                let b = a + 2 + c;
                let (x, y) = (a + 1, (b + 1) % n);
                if b < n
                    && y != a
                    && !g
                        .edges()
                        .iter()
                        .any(|e| (e.frm, e.to) == (perm[a], perm[b]) || (e.to, e.frm) == (perm[a], perm[b]))
                {
                    let mut g2: Graph<i64, false> = Graph::new(n);
                    for e in g.edges() {
                        g2.add(e.frm, e.to, 1);
                    }
                    g2.add(perm[a], perm[b], 1);
                    g2.add(perm[x], perm[y], 1);
                    g2.build();
                    // (a, b) と (a+1, b+1) は交わる(b + 1 が a に戻らないかぎり)
                    let simple = !g
                        .edges()
                        .iter()
                        .any(|e| (e.frm.min(e.to), e.frm.max(e.to)) == (perm[x].min(perm[y]), perm[x].max(perm[y])));
                    if simple && x != y {
                        assert!(!check_outerplanar(&perm, &g2));
                    }
                }
            }
        }
        // K4 には次数 2 の頂点が無い
        let mut g: Graph<i64, false> = Graph::new(4);
        for a in 0..4 {
            for b in a + 1..4 {
                g.add(a, b, 1);
            }
        }
        g.build();
        assert!(hamiltonian_cycle_outerplanar(&g).is_none());
    }

    /// 素朴な直並列判定: 辺の多重集合を、直列・並列の縮約で 1 本にできるか
    fn sp_naive(n: usize, edges: &[(usize, usize)], s: usize, t: usize) -> bool {
        let mut es: Vec<(usize, usize)> = edges.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
        loop {
            let mut changed = false;
            // 並列
            es.sort();
            let before = es.len();
            es.dedup();
            changed |= es.len() != before;
            // 直列
            for v in 0..n {
                if v == s || v == t {
                    continue;
                }
                let inc: Vec<usize> = (0..es.len()).filter(|&i| es[i].0 == v || es[i].1 == v).collect();
                let deg: usize = inc.iter().map(|&i| if es[i].0 == es[i].1 { 2 } else { 1 }).sum();
                if deg == 2 && inc.len() == 2 {
                    let a = es[inc[0]].0 + es[inc[0]].1 - v;
                    let b = es[inc[1]].0 + es[inc[1]].1 - v;
                    if a == b {
                        return false;
                    }
                    es.remove(inc[1]);
                    es.remove(inc[0]);
                    es.push((a.min(b), a.max(b)));
                    changed = true;
                    break;
                }
            }
            if !changed {
                break;
            }
        }
        es == [(s.min(t), s.max(t))]
    }

    #[test]
    fn series_parallel_matches_naive() {
        let mut yes = 0;
        for it in 0..3000 {
            let n = 2 + rng(6) as usize;
            let edges: Vec<(usize, usize)> = if it % 2 == 0 {
                // 直並列グラフを作る: 辺 (0, 1) から、辺を直列に割るか並列に増やす
                let mut es = vec![(0usize, 1usize)];
                let mut nv = 2;
                for _ in 0..rng(10) {
                    let i = rng(es.len() as u64) as usize;
                    if rng(2) == 0 && nv < n {
                        let (a, b) = es[i];
                        es[i] = (a, nv);
                        es.push((nv, b));
                        nv += 1;
                    } else {
                        es.push(es[i]);
                    }
                }
                es
            } else {
                (0..1 + rng(9))
                    .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                    .filter(|&(a, b)| a != b)
                    .collect()
            };
            if edges.is_empty() {
                continue;
            }
            let n = n.max(edges.iter().map(|&(a, b)| a.max(b) + 1).max().unwrap());
            let (s, t) = if it % 2 == 0 {
                (0, 1)
            } else {
                (0, 1 + rng(n as u64 - 1) as usize)
            };
            let mut sp = SeriesParallel::new(n, &edges);
            let ok = sp.build(s, t);
            assert_eq!(ok, sp_naive(n, &edges, s, t), "{n} {edges:?} {s} {t}");
            if !ok {
                continue;
            }
            yes += 1;
            let m = edges.len();
            let root = sp.root.unwrap();
            assert_eq!((sp.nodes[root].s, sp.nodes[root].t), (s, t));
            let mut leaf = vec![false; m];
            let mut st = vec![root];
            let mut visited = 0;
            while let Some(i) = st.pop() {
                visited += 1;
                let nd = &sp.nodes[i];
                match nd.ty {
                    SpType::Edge => {
                        assert!(i < m && !leaf[i] && nd.ch.is_empty());
                        leaf[i] = true;
                        assert!((nd.s, nd.t) == edges[i] || (nd.t, nd.s) == edges[i]);
                    }
                    SpType::Series => {
                        assert!(nd.ch.len() >= 2);
                        let mut v = nd.s;
                        for &c in &nd.ch {
                            assert!(sp.nodes[c].s == v && sp.nodes[c].ty != SpType::Series);
                            v = sp.nodes[c].t;
                        }
                        assert_eq!(v, nd.t);
                    }
                    SpType::Parallel => {
                        assert!(nd.ch.len() >= 2);
                        for &c in &nd.ch {
                            assert!(
                                (sp.nodes[c].s, sp.nodes[c].t) == (nd.s, nd.t) && sp.nodes[c].ty != SpType::Parallel
                            );
                        }
                    }
                }
                st.extend(nd.ch.iter().copied());
            }
            assert!(leaf.iter().all(|&b| b));
            assert_eq!(visited, sp.nodes.len());
        }
        assert!(yes > 500);
    }

    #[test]
    fn tutte_matches_naive() {
        for _ in 0..200 {
            let n = 1 + rng(6) as usize;
            let mut g: Graph<i64, false> = Graph::new(n);
            let mut es = vec![];
            for a in 0..n {
                for b in a + 1..n {
                    if rng(2) == 0 {
                        g.add(a, b, 1);
                        es.push((a, b));
                    }
                }
            }
            g.build();
            let comps = |mask: usize| -> usize {
                let mut uf = Dsu::new(n);
                for (i, &(a, b)) in es.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        uf.merge(a, b);
                    }
                }
                uf.groups().len()
            };
            let ke = comps((1 << es.len()) - 1);
            for (x, y) in [(1, 1), (2, 1), (1, 2), (0, 3), (5, 7), (2, 2), (998244352, 4)] {
                let (x, y) = (Mint::new(x), Mint::new(y));
                let mut want = Mint::new(0);
                for mask in 0..1usize << es.len() {
                    let ka = comps(mask);
                    let a = mask.count_ones() as usize;
                    want += (x - 1).pow((ka - ke) as u64) * (y - 1).pow((ka + a - n) as u64);
                }
                assert_eq!(tutte_polynomial_eval::<i64, Mod998244353, 8>(&g, x, y), want);
            }
        }
    }

    fn poly_mul(a: &[Mint], b: &[Mint]) -> Vec<Mint> {
        let mut c = vec![Mint::new(0); a.len() + b.len() - 1];
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                c[i + j] += x * y;
            }
        }
        c
    }

    /// det(I - xA) を順列で展開する
    fn det_naive(a: &[Vec<Mint>]) -> Vec<Mint> {
        let n = a.len();
        let mut ans = vec![Mint::new(0); n + 1];
        let mut p: Vec<usize> = (0..n).collect();
        loop {
            let inv = (0..n)
                .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                .filter(|&(i, j)| p[i] > p[j])
                .count();
            let mut f = vec![Mint::new(if inv % 2 == 0 { 1 } else { -1 })];
            for i in 0..n {
                f = poly_mul(&f, &[Mint::new(if p[i] == i { 1 } else { 0 }), -a[i][p[i]]]);
            }
            for (i, &c) in f.iter().enumerate() {
                if i <= n {
                    ans[i] += c;
                }
            }
            let Some(i) = (0..n.saturating_sub(1)).rev().find(|&i| p[i] < p[i + 1]) else {
                break;
            };
            let j = (i + 1..n).rev().find(|&j| p[j] > p[i]).unwrap();
            p.swap(i, j);
            p[i + 1..].reverse();
        }
        ans
    }

    /// P / Q の先頭 k 項(Q[0] = 1)
    fn series(p: &[Mint], q: &[Mint], k: usize) -> Vec<Mint> {
        assert_eq!(q[0], Mint::new(1));
        let mut res = vec![Mint::new(0); k];
        for i in 0..k {
            let mut v = p.get(i).copied().unwrap_or(Mint::new(0));
            for j in 1..=i.min(q.len() - 1) {
                v -= q[j] * res[i - j];
            }
            res[i] = v;
        }
        res
    }

    fn mat_pow_entries(a: &[Vec<Mint>], s: usize, t: usize, k: usize) -> Vec<Mint> {
        let n = a.len();
        let mut cur = vec![Mint::new(0); n];
        cur[s] = Mint::new(1);
        let mut res = vec![];
        for _ in 0..k {
            res.push(cur[t]);
            let mut nxt = vec![Mint::new(0); n];
            for i in 0..n {
                for j in 0..n {
                    nxt[j] += cur[i] * a[i][j];
                }
            }
            cur = nxt;
        }
        res
    }

    #[test]
    fn tree_char_poly_and_walk_match_naive() {
        for it in 0..300 {
            let n = 1 + rng(6) as usize;
            let allow_loop = it % 2 == 0;
            let mut g: Graph<i64, false> = Graph::new(n);
            let mut a = vec![vec![Mint::new(0); n]; n];
            for v in 1..n {
                let p = rng(v as u64) as usize;
                g.add(p, v, 1);
                a[p][v] = Mint::new(1 + rng(5));
                a[v][p] = Mint::new(1 + rng(5));
            }
            if allow_loop {
                for v in 0..n {
                    a[v][v] = Mint::new(rng(4));
                }
            }
            g.build();
            let q = characteristic_poly_of_tree_adjacency_matrix(&g, |i, j| a[i][j], allow_loop);
            assert_eq!(q, det_naive(&a));
            let (s, t) = (rng(n as u64) as usize, rng(n as u64) as usize);
            let (p, q2) = tree_walk_generating_function(&g, s, t, |i, j| a[i][j], allow_loop);
            assert_eq!(q2, q);
            assert_eq!(series(&p, &q2, 14), mat_pow_entries(&a, s, t, 14));
        }
    }

    #[test]
    fn annulus_walk_matches_naive() {
        for n in 1..=9usize {
            for s in 0..n {
                for t in 0..n {
                    for stay in [0u32, 1, 5] {
                        let mut a = vec![vec![Mint::new(0); n]; n];
                        for i in 0..n {
                            a[i][(i + 1) % n] += Mint::new(1);
                            a[i][(i + n - 1) % n] += Mint::new(1);
                            a[i][i] += Mint::new(stay);
                        }
                        let (p, q) = annulus_walk_generating_function::<Mod998244353>(n, s, t, Mint::new(stay));
                        assert_eq!(series(&p, &q, 20), mat_pow_entries(&a, s, t, 20), "{n} {s} {t} {stay}");
                    }
                }
            }
        }
    }
}
