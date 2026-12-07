//! 移植元: https://maspypy.github.io/library/graph/ds/static_toptree.hpp
//! ほか dynamic_tree_dp.hpp, dynamic_rerooting_tree_dp.hpp, distance_sum.hpp, bfs_numbering.hpp,
//! contour_query_range.hpp, fundamental_cut.hpp, tree_abeliangroup.hpp, static_tree_monoid.hpp,
//! graph/count_matching_on_tree.hpp

use crate::alg::group::Group;
use crate::alg::monoid::{MaxIdx, MinIdx, Reverse};
use crate::ds::sparse_table::DisjointSparseTable;
use crate::graph::base::Graph;
use crate::graph::centroid::centroid_decomposition_2;
use crate::graph::tree::Tree;
use crate::poly::ntt::convolution;
use ac_library::{Modulus, Monoid, Segtree, StaticModInt};
use std::collections::BinaryHeap;
use std::ops::{Add, Sub};

// region: StaticTopTree requires=Tree
/// 静的な top tree(木の形は固定)。頂点 v とその親への辺を合わせたものを「クラスタ」とし、
/// それらを rake(同じ上端を持つ 2 つを束ねる)と compress(縦に 2 つをつなぐ)で、高さ O(log N) の二分木にまとめる。
/// クラスタは上端(`a`、仮の頂点で中身には含まない)と下端(`b`)を持つ。
/// ノード 0..N が頂点 v のクラスタ、最後のノード 2N - 2 が木全体(上端は根の仮の親)。
pub struct StaticTopTree {
    pub n: usize,
    /// 親ノード。根は `usize::MAX`
    pub par: Vec<usize>,
    pub lch: Vec<usize>,
    pub rch: Vec<usize>,
    /// クラスタの上端と下端の頂点。上端が根の仮の親なら `usize::MAX`
    pub a: Vec<usize>,
    pub b: Vec<usize>,
    pub is_compress: Vec<bool>,
}

impl StaticTopTree {
    pub fn new<T>(tree: &Tree<T>) -> Self
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    {
        let n = tree.n;
        let mut s = StaticTopTree {
            n,
            par: vec![usize::MAX; n],
            lch: vec![usize::MAX; n],
            rch: vec![usize::MAX; n],
            a: (0..n).map(|v| tree.parent[v].unwrap_or(usize::MAX)).collect(),
            b: (0..n).collect(),
            is_compress: vec![false; n],
        };
        s.build_dfs(tree, tree.order[0]);
        assert!(s.par.len() == 2 * n - 1);
        s
    }

    fn new_node(&mut self, l: usize, r: usize, a: usize, b: usize, c: bool) -> usize {
        let v = self.par.len();
        self.par.push(usize::MAX);
        self.lch.push(l);
        self.rch.push(r);
        self.a.push(a);
        self.b.push(b);
        self.is_compress.push(c);
        self.par[l] = v;
        self.par[r] = v;
        v
    }

    /// heavy path の先頭 v から下をまとめる。戻り値は (高さ, ノード)。
    fn build_dfs<T>(&mut self, tree: &Tree<T>, v: usize) -> (usize, usize)
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    {
        let path = tree.heavy_path_at(v);
        let mut stack: Vec<(usize, usize)> = vec![(0, path[0])];
        for i in 1..path.len() {
            // path[i] に、path[i-1] の軽い子たちを rake する(高さの低いものから)
            let mut que: BinaryHeap<std::cmp::Reverse<(usize, usize)>> = BinaryHeap::new();
            let mut k = path[i];
            que.push(std::cmp::Reverse((0, k)));
            for c in tree.collect_light(path[i - 1]) {
                let x = self.build_dfs(tree, c);
                que.push(std::cmp::Reverse(x));
            }
            while que.len() >= 2 {
                let (h1, mut i1) = que.pop().unwrap().0;
                let (h2, mut i2) = que.pop().unwrap().0;
                if i2 == k {
                    std::mem::swap(&mut i1, &mut i2);
                }
                let i3 = self.new_node(i1, i2, self.a[i1], self.b[i1], false);
                if k == i1 {
                    k = i3;
                }
                que.push(std::cmp::Reverse((h1.max(h2) + 1, i3)));
            }
            stack.push(que.pop().unwrap().0);
            // 高さが釣り合うように compress する
            loop {
                let m = stack.len();
                if m >= 3 && (stack[m - 3].0 == stack[m - 2].0 || stack[m - 3].0 <= stack[m - 1].0) {
                    let top = stack.pop().unwrap();
                    self.merge_last_two(&mut stack);
                    stack.push(top);
                } else if m >= 2 && stack[m - 2].0 <= stack[m - 1].0 {
                    self.merge_last_two(&mut stack);
                } else {
                    break;
                }
            }
        }
        while stack.len() >= 2 {
            self.merge_last_two(&mut stack);
        }
        stack.pop().unwrap()
    }

    fn merge_last_two(&mut self, stack: &mut Vec<(usize, usize)>) {
        let (h2, k2) = stack.pop().unwrap();
        let (h1, k1) = stack.pop().unwrap();
        let k = self.new_node(k1, k2, self.a[k1], self.b[k2], true);
        stack.push((h1.max(h2) + 1, k));
    }

    /// 木全体の値を求める。全ノードの値を返す(最後の要素が木全体)。
    /// - `single(v)`: 頂点 v と、v の親への辺を合わせたクラスタ
    /// - `rake(x, y)`: 上端が同じ 2 つを束ねる。下端は x のものを残す
    /// - `compress(x, y)`: x の下端 = y の上端で、縦につなぐ
    pub fn tree_dp<X>(
        &self,
        single: impl Fn(usize) -> X,
        rake: impl Fn(&X, &X) -> X,
        compress: impl Fn(&X, &X) -> X,
    ) -> Vec<X> {
        let mut dp: Vec<X> = Vec::with_capacity(2 * self.n - 1);
        for k in 0..2 * self.n - 1 {
            let x = if k < self.n {
                single(k)
            } else if self.is_compress[k] {
                compress(&dp[self.lch[k]], &dp[self.rch[k]])
            } else {
                rake(&dp[self.lch[k]], &dp[self.rch[k]])
            };
            dp.push(x);
        }
        dp
    }
}
// endregion

// region: DynamicTreeDp requires=StaticTopTree
/// top tree に載せる木 DP。`X` はクラスタ(上端が仮の頂点)の値。
pub trait TopTreeDp {
    type X: Clone;
    /// 上端が同じ 2 つを束ねる。下端は l のもの。
    fn rake(l: &Self::X, r: &Self::X) -> Self::X;
    /// l の下端 = r の上端で、縦につなぐ。
    fn compress(l: &Self::X, r: &Self::X) -> Self::X;
}

/// 頂点(とその親への辺)の値を 1 点更新しながら、木全体の DP の値を O(log N) で保つ。根は固定。
pub struct DynamicTreeDp<D: TopTreeDp> {
    stt: StaticTopTree,
    dp: Vec<D::X>,
}

impl<D: TopTreeDp> DynamicTreeDp<D> {
    /// `single(v)`: 頂点 v と、v の親への辺を合わせたクラスタの値。
    pub fn new<T>(tree: &Tree<T>, single: impl Fn(usize) -> D::X) -> Self
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    {
        let stt = StaticTopTree::new(tree);
        let dp = stt.tree_dp(single, D::rake, D::compress);
        DynamicTreeDp { stt, dp }
    }

    pub fn set(&mut self, v: usize, x: D::X) {
        self.dp[v] = x;
        let mut i = self.stt.par[v];
        while i != usize::MAX {
            let (l, r) = (&self.dp[self.stt.lch[i]], &self.dp[self.stt.rch[i]]);
            self.dp[i] = if self.stt.is_compress[i] {
                D::compress(l, r)
            } else {
                D::rake(l, r)
            };
            i = self.stt.par[i];
        }
    }

    pub fn get(&self, v: usize) -> &D::X {
        &self.dp[v]
    }

    pub fn all_prod(&self) -> D::X {
        self.dp.last().unwrap().clone()
    }
}
// endregion

// region: DynamicRerootingTreeDp requires=DynamicTreeDp
/// 根を付け替えられる木 DP。クラスタを 2 つの向きで持つ。
/// - 型 0: 上端 s が仮の頂点(中身に含まない)で、s 側が根
/// - 型 1: 下端側の頂点 s が根(中身に含む)で、上端 t が仮の頂点
///
/// `TopTreeDp` の `rake` / `compress` は型 0 どうし。ここに型 1 が絡む 3 つを足す。
pub trait RerootingTopTreeDp: TopTreeDp {
    /// l は型 1(根 s)、r は型 0 で上端が s。r を s からぶら下げる。結果は型 1。
    fn rake2(l: &Self::X, r: &Self::X) -> Self::X;
    /// どちらも型 1 で、l の仮の端 = r の根。結果は型 1(根は l の根)。
    fn compress2(l: &Self::X, r: &Self::X) -> Self::X;
    /// l は型 1、r は型 0 で、l の仮の端 = r の上端(同じ仮の頂点)。r を仮の端の先にぶら下げる。結果は型 1。
    fn compress3(l: &Self::X, r: &Self::X) -> Self::X;
}

/// 頂点の値を 1 点更新しながら、「v を根にしたときの木全体の DP の値」を O(log N) で答える。
pub struct DynamicRerootingTreeDp<D: RerootingTopTreeDp> {
    stt: StaticTopTree,
    dp: Vec<(D::X, D::X)>,
}

impl<D: RerootingTopTreeDp> DynamicRerootingTreeDp<D> {
    /// `f(v)`: 頂点 v と親への辺のクラスタを、(型 0 = 親が仮, 型 1 = v が根で親が仮) の組で返す。
    pub fn new<T>(tree: &Tree<T>, f: impl Fn(usize) -> (D::X, D::X)) -> Self
    where
        T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    {
        let stt = StaticTopTree::new(tree);
        let n = stt.n;
        let mut dp: Vec<(D::X, D::X)> = (0..n).map(f).collect();
        for i in n..2 * n - 1 {
            let x = Self::merge(&stt, &dp, i);
            dp.push(x);
        }
        DynamicRerootingTreeDp { stt, dp }
    }

    fn merge(stt: &StaticTopTree, dp: &[(D::X, D::X)], i: usize) -> (D::X, D::X) {
        let (l, r) = (&dp[stt.lch[i]], &dp[stt.rch[i]]);
        if stt.is_compress[i] {
            (D::compress(&l.0, &r.0), D::compress2(&r.1, &l.1))
        } else {
            (D::rake(&l.0, &r.0), D::compress3(&l.1, &r.0))
        }
    }

    pub fn set(&mut self, v: usize, x: (D::X, D::X)) {
        self.dp[v] = x;
        let mut i = self.stt.par[v];
        while i != usize::MAX {
            self.dp[i] = Self::merge(&self.stt, &self.dp, i);
            i = self.stt.par[i];
        }
    }

    /// v を根にしたときの木全体の値(型 1。仮の端は元の根の仮の親)。
    pub fn all_prod(&self, v: usize) -> D::X {
        let stt = &self.stt;
        let mut i = v;
        // a: v を根とする型 1、b: a の根からぶら下げる型 0、c: a より v 側にある型 1
        let mut a: Option<D::X> = Some(self.dp[i].1.clone());
        let mut b: Option<D::X> = None;
        let mut c: Option<D::X> = None;
        loop {
            let p = stt.par[i];
            if p == usize::MAX {
                break;
            }
            let (l, r) = (stt.lch[p], stt.rch[p]);
            if stt.is_compress[p] {
                if l == i {
                    b = Some(match &b {
                        None => self.dp[r].0.clone(),
                        Some(b) => D::compress(b, &self.dp[r].0),
                    });
                } else {
                    a = Some(match &a {
                        None => self.dp[l].1.clone(),
                        Some(a) => D::compress2(a, &self.dp[l].1),
                    });
                }
            } else if l == i {
                match &a {
                    None => {
                        b = Some(match &b {
                            None => self.dp[r].0.clone(),
                            Some(b) => D::rake(b, &self.dp[r].0),
                        })
                    }
                    Some(x) => a = Some(D::compress3(x, &self.dp[r].0)),
                }
            } else {
                match a.take() {
                    None => c = Some(D::compress3(c.as_ref().unwrap(), b.as_ref().unwrap())),
                    Some(x) => {
                        let x = match &b {
                            None => x,
                            Some(b) => D::rake2(&x, b),
                        };
                        c = Some(match &c {
                            None => x,
                            Some(c) => D::compress2(c, &x),
                        });
                    }
                }
                b = Some(self.dp[l].0.clone());
            }
            i = p;
        }
        let a = a.unwrap();
        let a = match &b {
            None => a,
            Some(b) => D::rake2(&a, b),
        };
        match &c {
            None => a,
            Some(c) => D::compress2(c, &a),
        }
    }
}
// endregion

// region: DistanceSum requires=StaticTopTree
/// 木の頂点に個数(重み)を置き、「全部の対の距離の和」「v からの距離の和」を O(log N) で保つ。
pub struct DistanceSum {
    n: usize,
    stt: StaticTopTree,
    elen: Vec<i64>,
    /// (対の距離の和, 個数, 上端からの距離の和, 下端からの距離の和, 上端と下端の距離)
    dp: Vec<[i64; 5]>,
}

impl DistanceSum {
    /// 全頂点の個数 0 で始める。辺の重みは `Tree<i64>` のもの。
    pub fn new(tree: &Tree<i64>) -> Self {
        let n = tree.n;
        let stt = StaticTopTree::new(tree);
        let elen: Vec<i64> = (0..n)
            .map(|v| tree.parent[v].map_or(0, |p| tree.depth_weighted[v] - tree.depth_weighted[p]))
            .collect();
        let dp = stt.tree_dp(|v| [0, 0, 0, 0, elen[v]], Self::rake, Self::compress);
        DistanceSum { n, stt, elen, dp }
    }

    fn rake(l: &[i64; 5], r: &[i64; 5]) -> [i64; 5] {
        [
            l[0] + r[0] + l[1] * r[2] + r[1] * l[2],
            l[1] + r[1],
            l[2] + r[2],
            l[3] + r[2] + l[4] * r[1],
            l[4],
        ]
    }

    fn compress(l: &[i64; 5], r: &[i64; 5]) -> [i64; 5] {
        [
            l[0] + r[0] + l[1] * r[2] + r[1] * l[3],
            l[1] + r[1],
            l[2] + r[2] + r[1] * l[4],
            l[3] + r[3] + l[1] * r[4],
            l[4] + r[4],
        ]
    }

    fn single(d: i64, cnt: i64) -> [i64; 5] {
        [0, cnt, d * cnt, 0, d]
    }

    /// 頂点 v の個数を x にする。
    pub fn set(&mut self, v: usize, x: i64) {
        self.dp[v] = Self::single(self.elen[v], x);
        let mut i = self.stt.par[v];
        while i != usize::MAX {
            let (l, r) = (&self.dp[self.stt.lch[i]], &self.dp[self.stt.rch[i]]);
            self.dp[i] = if self.stt.is_compress[i] {
                Self::compress(l, r)
            } else {
                Self::rake(l, r)
            };
            i = self.stt.par[i];
        }
    }

    pub fn add(&mut self, v: usize, x: i64) {
        self.set(v, self.dp[v][1] + x);
    }

    /// Σ(対 {a, b}) 個数[a] × 個数[b] × dist(a, b)
    pub fn all_pairs_sum(&self) -> i64 {
        self.dp[2 * self.n - 2][0]
    }

    /// Σ(u) 個数[u] × dist(v, u)
    pub fn query(&self, v: usize) -> i64 {
        let now = self.all_pairs_sum();
        let mut x = Self::single(self.elen[v], self.dp[v][1] + 1);
        let mut i = v;
        while i != 2 * self.n - 2 {
            let p = self.stt.par[i];
            let (l, r) = (self.stt.lch[p], self.stt.rch[p]);
            let (ld, rd) = (
                if l == i { &x } else { &self.dp[l] },
                if r == i { &x } else { &self.dp[r] },
            );
            x = if self.stt.is_compress[p] {
                Self::compress(ld, rd)
            } else {
                Self::rake(ld, rd)
            };
            i = p;
        }
        x[0] - now
    }
}
// endregion

// region: CountMatchingOnTree requires=StaticTopTree,Ntt,Graph
/// 木のマッチングを辺数ごとに数える。`ans[k]` = 辺 k 本のマッチングの個数。O(N log^2 N)。
/// 木の隣接行列の特性多項式(= マッチング多項式)を求めることと同じ。
pub fn count_matching_on_tree<T, M: Modulus>(g: &Graph<T, false>) -> Vec<StaticModInt<M>>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    type P<M> = Vec<StaticModInt<M>>;
    // [上端がマッチングに使われたか][下端が使われたか] ごとの、辺数の多項式
    type D<M> = [[P<M>; 2]; 2];
    fn add<M: Modulus>(f: &mut P<M>, g: &[StaticModInt<M>], shift: usize) {
        if g.is_empty() {
            return;
        }
        if f.len() < g.len() + shift {
            f.resize(g.len() + shift, StaticModInt::new(0));
        }
        for (i, &x) in g.iter().enumerate() {
            f[shift + i] += x;
        }
    }
    let tree = Tree::new(g, 0);
    let stt = StaticTopTree::new(&tree);
    let single = |v: usize| -> D<M> {
        let mut x: D<M> = Default::default();
        x[0][0] = vec![StaticModInt::new(1)];
        if tree.parent[v].is_some() {
            // 親への辺を使う
            x[1][1] = vec![StaticModInt::new(0), StaticModInt::new(1)];
        }
        x
    };
    // 上端を共有する。r の下端は中に隠れる
    let rake = |l: &D<M>, r: &D<M>| -> D<M> {
        let mut z: D<M> = Default::default();
        for xr in 0..2 {
            let mut rs = r[xr][0].clone();
            add(&mut rs, &r[xr][1], 0);
            for xl in 0..2 - xr {
                for y in 0..2 {
                    add(&mut z[xl | xr][y], &convolution(&l[xl][y], &rs), 0);
                }
            }
        }
        z
    };
    // l の下端 = r の上端。その頂点は高々 1 回しか使えない
    let compress = |l: &D<M>, r: &D<M>| -> D<M> {
        let mut z: D<M> = Default::default();
        for x in 0..2 {
            for y in 0..2 {
                let mut l_any = l[x][0].clone();
                add(&mut l_any, &l[x][1], 0);
                // r 側が中間の頂点を使わないなら l 側は自由、使うなら l 側は使わない
                add(&mut z[x][y], &convolution(&l_any, &r[0][y]), 0);
                add(&mut z[x][y], &convolution(&l[x][0], &r[1][y]), 0);
            }
        }
        z
    };
    let dp = stt.tree_dp(single, rake, compress);
    let mut ans = vec![];
    for row in dp.last().unwrap() {
        for p in row {
            add(&mut ans, p, 0);
        }
    }
    ans
}
// endregion

// region: BfsNumbering requires=Graph
/// 木の頂点に BFS 順の番号を付ける。「v の部分木のうち深さ d の頂点」や「v から距離 r 以内の頂点」が、
/// BFS 順の上で少数の区間になる。
pub struct BfsNumbering {
    /// BFS 順の頂点列と、頂点 → BFS 順の番号
    pub order: Vec<usize>,
    pub id: Vec<usize>,
    pub depth: Vec<usize>,
    pub parent: Vec<Option<usize>>,
    lid: Vec<usize>,
    rid: Vec<usize>,
    /// BFS 順に並べた DFS 順の番号。同じ深さの中では昇順
    lid_seq: Vec<usize>,
    /// 深さ d の頂点は BFS 順で [dep_ids[d], dep_ids[d+1])
    dep_ids: Vec<usize>,
}

impl BfsNumbering {
    pub fn new<T: Copy>(g: &Graph<T, false>, root: usize) -> Self {
        let n = g.n();
        let mut parent = vec![None; n];
        let mut depth = vec![0; n];
        let mut id = vec![0; n];
        let mut order = vec![root];
        let mut i = 0;
        while i < order.len() {
            let v = order[i];
            id[v] = i;
            i += 1;
            for e in &g[v] {
                if Some(e.to) != parent[v] {
                    parent[e.to] = Some(v);
                    depth[e.to] = depth[v] + 1;
                    order.push(e.to);
                }
            }
        }
        // 子を同じ順にたどる DFS 順
        let (mut lid, mut rid) = (vec![0; n], vec![0; n]);
        let mut cnt = 0;
        let mut st = vec![(root, 0usize)];
        lid[root] = 0;
        cnt += 1;
        while let Some(top) = st.last_mut() {
            let v = top.0;
            if top.1 == g[v].len() {
                rid[v] = cnt;
                st.pop();
                continue;
            }
            let to = g[v][top.1].to;
            top.1 += 1;
            if Some(to) != parent[v] {
                lid[to] = cnt;
                cnt += 1;
                st.push((to, 0));
            }
        }
        let d = depth.iter().copied().max().unwrap_or(0);
        let mut dep_ids = vec![0; d + 2];
        for v in 0..n {
            dep_ids[depth[v] + 1] += 1;
        }
        for k in 0..=d {
            dep_ids[k + 1] += dep_ids[k];
        }
        let lid_seq = order.iter().map(|&v| lid[v]).collect();
        BfsNumbering {
            order,
            id,
            depth,
            parent,
            lid,
            rid,
            lid_seq,
            dep_ids,
        }
    }

    /// v の部分木のうち、深さ(根からの距離)が `dep` の頂点の、BFS 順での区間 [l, r)。
    pub fn calc_range(&self, v: usize, dep: usize) -> (usize, usize) {
        assert!(dep >= self.depth[v]);
        if dep + 1 >= self.dep_ids.len() {
            return (0, 0);
        }
        let (l, r) = (self.dep_ids[dep], self.dep_ids[dep + 1]);
        let seq = &self.lid_seq[l..r];
        (
            l + seq.partition_point(|&x| x < self.lid[v]),
            l + seq.partition_point(|&x| x < self.rid[v]),
        )
    }

    /// v から距離 r 以内の頂点の、BFS 順での区間の一覧(重なりなし、O(r) 個)。
    pub fn disk_range(&self, v: usize, r: usize) -> Vec<(usize, usize)> {
        let mut res = vec![];
        let mut cur = Some(v);
        for k in 0..=r {
            let Some(v) = cur else { break };
            // k 個上の祖先の部分木から、深いほう 2 層だけ取る(残りはさらに上の祖先が拾う)
            let d = self.depth[v];
            let hi = d + r - k;
            let lo = if self.parent[v].is_none() {
                0
            } else {
                hi.saturating_sub(1).max(d)
            };
            for i in lo.max(d)..=hi {
                let (a, b) = self.calc_range(v, i);
                if a < b {
                    res.push((a, b));
                }
            }
            cur = self.parent[v];
        }
        res
    }
}
// endregion

// region: ContourQueryRange requires=CentroidDecomposition
/// 木で「v からの距離が [l, r) の頂点全体」を、長さ `size()` の列の O(log N) 個の区間に対応させる。
/// 各頂点 u は列の O(log N) 個の位置 `get_indices(u)` に現れる。u の値をその全部に書いておけば、
/// `get_contour_range(v, l, r)` の区間の和が「距離 [l, r) の頂点の値の和」になる。v 自身(距離 0)は含まない。
pub struct ContourQueryRange {
    comp: Vec<usize>,
    dep: Vec<usize>,
    info_idx: Vec<usize>,
    info_indptr: Vec<usize>,
    comp_range: Vec<usize>,
}

impl ContourQueryRange {
    pub fn new<T: Copy>(g: &Graph<T, false>) -> Self {
        let n = g.n();
        let (mut vs_all, mut comp, mut dep) = (vec![], vec![], vec![]);
        let mut comp_range = vec![0];
        let mut p = 0;
        centroid_decomposition_2(g, |par, vs, color| {
            let m = par.len();
            let mut dist = vec![0usize; m];
            for v in 1..m {
                dist[v] = dist[par[v]] + 1;
            }
            // 色 c1 の側と、それより大きい色の側を向かい合わせにする
            for c1 in 0..2i8 {
                let a: Vec<usize> = (0..m).filter(|&v| color[v] == c1).collect();
                let b: Vec<usize> = (0..m).filter(|&v| color[v] > c1).collect();
                if a.is_empty() || b.is_empty() {
                    continue;
                }
                for side in [&a, &b] {
                    let mut mx = 0;
                    for &v in side {
                        vs_all.push(vs[v]);
                        comp.push(p);
                        dep.push(dist[v]);
                        mx = mx.max(dist[v]);
                    }
                    comp_range.push(comp_range.last().unwrap() + mx + 1);
                    p += 1;
                }
            }
        });
        let mut info_indptr = vec![0; n + 1];
        for &v in &vs_all {
            info_indptr[v + 1] += 1;
        }
        for v in 0..n {
            info_indptr[v + 1] += info_indptr[v];
        }
        let mut counter = info_indptr.clone();
        let mut info_idx = vec![0; vs_all.len()];
        for (i, &v) in vs_all.iter().enumerate() {
            info_idx[counter[v]] = i;
            counter[v] += 1;
        }
        ContourQueryRange {
            comp,
            dep,
            info_idx,
            info_indptr,
            comp_range,
        }
    }

    /// 列の長さ。
    pub fn size(&self) -> usize {
        *self.comp_range.last().unwrap()
    }

    /// v からの距離が [l, r) の頂点(v 自身を除く)に対応する区間の一覧。
    pub fn get_contour_range(&self, v: usize, l: usize, r: usize) -> Vec<(usize, usize)> {
        let mut res = vec![];
        for k in self.info_indptr[v]..self.info_indptr[v + 1] {
            let idx = self.info_idx[k];
            let p = self.comp[idx] ^ 1;
            let (base, len) = (self.comp_range[p], self.comp_range[p + 1] - self.comp_range[p]);
            let lo = l.saturating_sub(self.dep[idx]);
            let hi = r.saturating_sub(self.dep[idx]).min(len);
            if lo < hi {
                res.push((base + lo, base + hi));
            }
        }
        res
    }

    /// 頂点 v が現れる位置の一覧。
    pub fn get_indices(&self, v: usize) -> Vec<usize> {
        (self.info_indptr[v]..self.info_indptr[v + 1])
            .map(|k| {
                let idx = self.info_idx[k];
                self.comp_range[self.comp[idx]] + self.dep[idx]
            })
            .collect()
    }
}
// endregion

// region: FundamentalCut requires=Tree,MaxIdx,MinIdx
/// 木と頂点の組 M 個。組ごとに有効・無効を切り替えながら、
/// 「辺 (v, 親) で分かれる(片方だけが v の部分木にある)有効な組」を 1 つ答える。
pub struct FundamentalCut<'a, T> {
    tree: &'a Tree<T>,
    a: Vec<usize>,
    b: Vec<usize>,
    on: Vec<bool>,
    rk_a: Vec<usize>,
    rk_b: Vec<usize>,
    fa: Vec<usize>,
    fb: Vec<usize>,
    /// a の昇順に並べた b の最大と、b の昇順に並べた a の最小
    seg_ab: Segtree<MaxIdx<usize, true>>,
    seg_ba: Segtree<MinIdx<usize, true>>,
}

impl<'a, T> FundamentalCut<'a, T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    /// `pairs[i]` = (頂点, 頂点, 最初から有効か)。
    pub fn new(tree: &'a Tree<T>, pairs: &[(usize, usize, bool)]) -> Self {
        let (n, m) = (tree.n, pairs.len());
        let (mut a, mut b, mut on) = (vec![], vec![], vec![]);
        for &(x, y, t) in pairs {
            let (x, y) = (tree.lid[x], tree.lid[y]);
            a.push(x.min(y));
            b.push(x.max(y));
            on.push(t);
        }
        let mut ia: Vec<usize> = (0..m).collect();
        ia.sort_by_key(|&i| a[i]);
        let mut ib: Vec<usize> = (0..m).collect();
        ib.sort_by_key(|&i| b[i]);
        let (mut rk_a, mut rk_b) = (vec![0; m], vec![0; m]);
        for k in 0..m {
            rk_a[ia[k]] = k;
            rk_b[ib[k]] = k;
        }
        let seg_ab = Segtree::from(ia.iter().map(|&i| on[i].then_some((b[i], i))).collect::<Vec<_>>());
        let seg_ba = Segtree::from(ib.iter().map(|&i| on[i].then_some((a[i], i))).collect::<Vec<_>>());
        let (mut fa, mut fb) = (vec![0; n + 1], vec![0; n + 1]);
        for i in 0..m {
            fa[a[i] + 1] += 1;
            fb[b[i] + 1] += 1;
        }
        for i in 0..n {
            fa[i + 1] += fa[i];
            fb[i + 1] += fb[i];
        }
        FundamentalCut {
            tree,
            a,
            b,
            on,
            rk_a,
            rk_b,
            fa,
            fb,
            seg_ab,
            seg_ba,
        }
    }

    pub fn set_on(&mut self, i: usize) {
        if !self.on[i] {
            self.on[i] = true;
            self.seg_ab.set(self.rk_a[i], Some((self.b[i], i)));
            self.seg_ba.set(self.rk_b[i], Some((self.a[i], i)));
        }
    }

    pub fn set_off(&mut self, i: usize) {
        if self.on[i] {
            self.on[i] = false;
            self.seg_ab.set(self.rk_a[i], None);
            self.seg_ba.set(self.rk_b[i], None);
        }
    }

    /// 辺 (v, v の親) で分かれる有効な組の番号を 1 つ。無ければ `None`。
    pub fn query(&self, v: usize) -> Option<usize> {
        let (l, r) = (self.tree.lid[v], self.tree.rid[v]);
        // 組 (a, b)(a <= b)が辺 (v, 親) で分かれるのは、v の部分木 [l, r) に片方だけ入るとき。
        // a が入って b が外(b >= r)か、b が入って a が外(a < l)かの 2 通りを、a 順・b 順のセグ木で別々に調べる
        if let Some((b, i)) = self.seg_ab.prod(self.fa[l]..self.fa[r]) {
            if r <= b {
                return Some(i);
            }
        }
        if let Some((a, i)) = self.seg_ba.prod(self.fb[l]..self.fb[r]) {
            if a < l {
                return Some(i);
            }
        }
        None
    }
}
// endregion

// region: TreeAbelianGroup requires=Tree,Group
struct TagFenwick<G: Group> {
    dat: Vec<G::S>,
}

impl<G: Group> TagFenwick<G> {
    fn new(mut dat: Vec<G::S>) -> Self {
        let n = dat.len();
        for i in 1..=n {
            let j = i + (i & i.wrapping_neg());
            if j <= n {
                dat[j - 1] = G::binary_operation(&dat[j - 1], &dat[i - 1]);
            }
        }
        TagFenwick { dat }
    }
    fn add(&mut self, i: usize, x: &G::S) {
        let mut i = i + 1;
        while i <= self.dat.len() {
            self.dat[i - 1] = G::binary_operation(&self.dat[i - 1], x);
            i += i & i.wrapping_neg();
        }
    }
    fn prefix(&self, mut i: usize) -> G::S {
        let mut s = G::identity();
        while i > 0 {
            s = G::binary_operation(&s, &self.dat[i - 1]);
            i &= i - 1;
        }
        s
    }
    fn prod(&self, l: usize, r: usize) -> G::S {
        G::binary_operation(&G::inverse(&self.prefix(l)), &self.prefix(r))
    }
}

/// 木の頂点(`EDGE = false`)または辺(`EDGE = true`)に可換群の値を載せ、1 点加算とパス・部分木の和を O(log N) で行う。
/// パスは Euler tour の上の Fenwick 木 1 本で済む(HLD + セグ木の log^2 が log になる)。
/// `PATH` / `SUBTREE` は、パスの和・部分木の和のうち使うほうだけ true にする(使わない側の更新を省く)。
pub struct TreeAbelianGroup<'a, T, G: Group, const EDGE: bool, const PATH: bool, const SUBTREE: bool> {
    tree: &'a Tree<T>,
    bit: TagFenwick<G>,
    bit_subtree: TagFenwick<G>,
}

impl<'a, T, G: Group, const EDGE: bool, const PATH: bool, const SUBTREE: bool>
    TreeAbelianGroup<'a, T, G, EDGE, PATH, SUBTREE>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    /// `f(i)` は頂点 i(`EDGE` なら辺 id i)の初期値。
    pub fn new(tree: &'a Tree<T>, f: impl Fn(usize) -> G::S) -> Self {
        let n = tree.n;
        let mut raw_1 = vec![G::identity(); if PATH { 2 * n } else { 0 }];
        let mut raw_2 = vec![G::identity(); if SUBTREE { n } else { 0 }];
        for v in 0..n {
            let x = if EDGE {
                tree.v_to_e[v].map_or_else(G::identity, &f)
            } else {
                f(v)
            };
            if PATH {
                raw_1[tree.erid(v)] = G::inverse(&x);
                raw_1[tree.elid(v)] = x.clone();
            }
            if SUBTREE {
                raw_2[tree.lid[v]] = x;
            }
        }
        TreeAbelianGroup {
            tree,
            bit: TagFenwick::new(raw_1),
            bit_subtree: TagFenwick::new(raw_2),
        }
    }

    /// 頂点 i(`EDGE` なら辺 id i)に x を足す。
    pub fn add(&mut self, i: usize, x: &G::S) {
        let v = if EDGE { self.tree.e_to_v[i] } else { i };
        if PATH {
            self.bit.add(self.tree.elid(v), x);
            self.bit.add(self.tree.erid(v), &G::inverse(x));
        }
        if SUBTREE {
            self.bit_subtree.add(self.tree.lid[v], x);
        }
    }

    /// パス frm - to の和。
    pub fn prod_path(&self, frm: usize, to: usize) -> G::S {
        assert!(PATH);
        let t = self.tree;
        let lca = t.lca(frm, to);
        // frm から lca の手前までと、lca(辺なら lca の次)から to まで
        let x1 = self.bit.prod(t.elid(lca) + 1, t.elid(frm) + 1);
        let x2 = self.bit.prod(t.elid(lca) + EDGE as usize, t.elid(to) + 1);
        G::binary_operation(&x1, &x2)
    }

    /// u の部分木の和。`root` を渡すと、根を `root` に付け替えたときの部分木(頂点に値を載せた場合だけ)。
    pub fn prod_subtree(&self, u: usize, root: Option<usize>) -> G::S {
        assert!(SUBTREE);
        let t = self.tree;
        let (l, r) = (t.lid[u], t.rid[u]);
        match root {
            Some(rt) if rt == u => self.bit_subtree.prefix(t.n),
            Some(rt) if t.in_subtree(rt, u) => {
                assert!(!EDGE);
                let c = t.jump(u, rt, 1).unwrap();
                G::binary_operation(
                    &self.bit_subtree.prefix(t.lid[c]),
                    &self.bit_subtree.prod(t.rid[c], t.n),
                )
            }
            _ => self.bit_subtree.prod(l + EDGE as usize, r),
        }
    }
}
// endregion

// region: StaticTreeMonoid requires=Tree,Reverse,DisjointSparseTable
/// 書き換えの無い木のパス積。`TreeMonoid` のセグ木を disjoint sparse table に替えたもので、
/// パスの積が O(log N)(heavy path の本数ぶん)になる。構築は O(N log N)。
pub struct StaticTreeMonoid<'a, T, M: Monoid, const EDGE: bool> {
    tree: &'a Tree<T>,
    seg: DisjointSparseTable<M>,
    seg_r: DisjointSparseTable<Reverse<M>>,
}

impl<'a, T, M, const EDGE: bool> StaticTreeMonoid<'a, T, M, EDGE>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    M: Monoid,
{
    /// `f(i)` は頂点 i(`EDGE` なら辺 id i)の値。
    pub fn new(tree: &'a Tree<T>, f: impl Fn(usize) -> M::S) -> Self {
        let dat: Vec<M::S> = (0..tree.n)
            .map(|k| {
                let v = tree.order[k];
                if !EDGE {
                    f(v)
                } else {
                    tree.v_to_e[v].map_or_else(M::identity, &f)
                }
            })
            .collect();
        StaticTreeMonoid {
            tree,
            seg: dat.clone().into(),
            seg_r: dat.into(),
        }
    }

    /// lid 上の閉区間 [a, b](a > b なら上り)の積。
    fn get_prod(&self, a: usize, b: usize) -> M::S {
        if a <= b {
            self.seg.prod(a, b + 1)
        } else {
            self.seg_r.prod(b, a + 1)
        }
    }

    /// u から v へのパス上の値を u 側から順に掛けた積。
    pub fn prod_path(&self, u: usize, v: usize) -> M::S {
        self.tree
            .path_decomposition(u, v, EDGE)
            .into_iter()
            .fold(M::identity(), |acc, (a, b)| {
                M::binary_operation(&acc, &self.get_prod(a, b))
            })
    }

    /// u の部分木の積(`EDGE` なら u と親を結ぶ辺は含まない)。
    pub fn prod_subtree(&self, u: usize) -> M::S {
        self.seg.prod(self.tree.lid[u] + EDGE as usize, self.tree.rid[u])
    }

    /// u→v のパス上で `check(prod_path(u, x))` が true になる最後の頂点 x。
    /// u だけでも false なら `None`(`EDGE` なら単位元で false のとき)。
    pub fn max_path(&self, check: impl Fn(&M::S) -> bool, u: usize, v: usize) -> Option<usize> {
        let t = self.tree;
        let mut u = u;
        let mut val = M::identity();
        // (a, b, 上りか)。辺 1 本だけの区間は a == b になるので、向きを別に持つ
        let segs: Vec<(usize, usize, bool)> = if EDGE {
            if !check(&M::identity()) {
                return None;
            }
            let lca = t.lca(u, v);
            let up = t
                .path_decomposition(u, lca, true)
                .into_iter()
                .map(|(a, b)| (a, b, true));
            let down = t
                .path_decomposition(lca, v, true)
                .into_iter()
                .map(|(a, b)| (a, b, false));
            up.chain(down).collect()
        } else {
            if !check(&self.prod_path(u, u)) {
                return None;
            }
            t.path_decomposition(u, v, false)
                .into_iter()
                .map(|(a, b)| (a, b, a > b))
                .collect()
        };
        for (a, b, up) in segs {
            let x = self.get_prod(a, b);
            let next = M::binary_operation(&val, &x);
            if check(&next) {
                val = next;
                u = if EDGE && up {
                    t.parent[t.order[b]].unwrap()
                } else {
                    t.order[b]
                };
                continue;
            }
            let check_tmp = |x: &M::S| check(&M::binary_operation(&val, x));
            if !up {
                let i = self.seg.max_right(a, check_tmp);
                return Some(if i == a { u } else { t.order[i - 1] });
            }
            let i = self.seg_r.min_left(a + 1, check_tmp);
            if i == a + 1 {
                return Some(u);
            }
            return Some(if EDGE {
                t.parent[t.order[i]].unwrap()
            } else {
                t.order[i]
            });
        }
        Some(v)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::monoid::Affine;
    use crate::random::rng;
    use ac_library::{Additive, ModInt998244353 as Mint};

    fn rand_tree(n: usize, wmax: u64) -> Graph<i64, false> {
        let mut g = Graph::new(n);
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            perm.swap(i, rng(i as u64 + 1) as usize);
        }
        for v in 1..n {
            // 道っぽい木と、ばらけた木を混ぜる
            let p = if rng(3) == 0 { v - 1 } else { rng(v as u64) as usize };
            g.add(perm[p], perm[v], 1 + rng(wmax) as i64);
        }
        g.build();
        g
    }

    fn all_dist(g: &Graph<i64, false>, weighted: bool) -> Vec<Vec<i64>> {
        let n = g.n();
        (0..n)
            .map(|s| {
                let mut d = vec![-1; n];
                d[s] = 0;
                let mut st = vec![s];
                while let Some(v) = st.pop() {
                    for e in &g[v] {
                        if d[e.to] < 0 {
                            d[e.to] = d[v] + if weighted { e.cost } else { 1 };
                            st.push(e.to);
                        }
                    }
                }
                d
            })
            .collect()
    }

    /// (型, 根, 仮の端, 個数, 根からの距離の和, 両端の距離)
    #[derive(Clone, Debug)]
    struct Dt {
        ty: u8,
        s: usize,
        t: usize,
        cnt: i64,
        sum: i64,
        len: i64,
    }
    struct DistDp;
    impl TopTreeDp for DistDp {
        type X = Dt;
        fn rake(l: &Dt, r: &Dt) -> Dt {
            assert!(l.ty == 0 && r.ty == 0 && l.s == r.s);
            Dt {
                ty: 0,
                s: l.s,
                t: l.t,
                cnt: l.cnt + r.cnt,
                sum: l.sum + r.sum,
                len: l.len,
            }
        }
        fn compress(l: &Dt, r: &Dt) -> Dt {
            assert!(l.ty == 0 && r.ty == 0 && l.t == r.s);
            Dt {
                ty: 0,
                s: l.s,
                t: r.t,
                cnt: l.cnt + r.cnt,
                sum: l.sum + r.sum + r.cnt * l.len,
                len: l.len + r.len,
            }
        }
    }
    impl RerootingTopTreeDp for DistDp {
        fn rake2(l: &Dt, r: &Dt) -> Dt {
            assert!(l.ty == 1 && r.ty == 0 && l.s == r.s);
            Dt {
                ty: 1,
                s: l.s,
                t: l.t,
                cnt: l.cnt + r.cnt,
                sum: l.sum + r.sum,
                len: l.len,
            }
        }
        fn compress2(l: &Dt, r: &Dt) -> Dt {
            assert!(l.ty == 1 && r.ty == 1 && l.t == r.s);
            Dt {
                ty: 1,
                s: l.s,
                t: r.t,
                cnt: l.cnt + r.cnt,
                sum: l.sum + r.sum + r.cnt * l.len,
                len: l.len + r.len,
            }
        }
        fn compress3(l: &Dt, r: &Dt) -> Dt {
            assert!(l.ty == 1 && r.ty == 0 && l.t == r.s);
            Dt {
                ty: 1,
                s: l.s,
                t: l.t,
                cnt: l.cnt + r.cnt,
                sum: l.sum + r.sum + r.cnt * l.len,
                len: l.len,
            }
        }
    }

    #[test]
    fn top_tree_dps_match_naive() {
        for _ in 0..300 {
            let n = 1 + rng(25) as usize;
            let g = rand_tree(n, 9);
            let root = rng(n as u64) as usize;
            let tree = Tree::new(&g, root);
            let dist = all_dist(&g, true);
            let stt = StaticTopTree::new(&tree);
            // 高さが O(log N)
            let mut h = vec![0usize; 2 * n - 1];
            for k in n..2 * n - 1 {
                h[k] = h[stt.lch[k]].max(h[stt.rch[k]]) + 1;
            }
            assert!(h[2 * n - 2] <= 4 * (usize::BITS - n.leading_zeros()) as usize);

            let mut w: Vec<i64> = (0..n).map(|_| rng(5) as i64).collect();
            let elen = |v: usize| tree.parent[v].map_or(0, |p| tree.depth_weighted[v] - tree.depth_weighted[p]);
            let par = |v: usize| tree.parent[v].unwrap_or(usize::MAX);
            let single = |v: usize, w: i64| -> (Dt, Dt) {
                (
                    Dt {
                        ty: 0,
                        s: par(v),
                        t: v,
                        cnt: w,
                        sum: w * elen(v),
                        len: elen(v),
                    },
                    Dt {
                        ty: 1,
                        s: v,
                        t: par(v),
                        cnt: w,
                        sum: 0,
                        len: elen(v),
                    },
                )
            };
            let mut dp1 = DynamicTreeDp::<DistDp>::new(&tree, |v| single(v, w[v]).0);
            let mut dp2 = DynamicRerootingTreeDp::<DistDp>::new(&tree, |v| single(v, w[v]));
            let mut ds = DistanceSum::new(&tree);
            for v in 0..n {
                ds.set(v, w[v]);
            }
            for _ in 0..30 {
                let v = rng(n as u64) as usize;
                w[v] = rng(5) as i64;
                dp1.set(v, single(v, w[v]).0);
                dp2.set(v, single(v, w[v]));
                if rng(2) == 0 {
                    ds.set(v, w[v]);
                } else {
                    let old = ds.dp[v][1];
                    ds.add(v, w[v] - old);
                }
                let from = |s: usize| (0..n).map(|u| w[u] * dist[s][u]).sum::<i64>();
                let x = dp1.all_prod();
                assert_eq!((x.cnt, x.sum), (w.iter().sum::<i64>(), from(root)));
                let s = rng(n as u64) as usize;
                let x = dp2.all_prod(s);
                assert_eq!((x.ty, x.s, x.cnt, x.sum), (1, s, w.iter().sum::<i64>(), from(s)));
                assert_eq!(ds.query(s), from(s));
                let mut pairs = 0;
                for a in 0..n {
                    for b in a + 1..n {
                        pairs += w[a] * w[b] * dist[a][b];
                    }
                }
                assert_eq!(ds.all_pairs_sum(), pairs);
            }
        }
    }

    #[test]
    fn count_matching_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(11) as usize;
            let g = rand_tree(n, 1);
            let mut want = vec![0u32; n / 2 + 1];
            let m = g.m();
            for mask in 0..1usize << m {
                let mut used = 0usize;
                let mut ok = true;
                for (i, e) in g.edges().iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        let bits = 1 << e.frm | 1 << e.to;
                        ok &= used & bits == 0;
                        used |= bits;
                    }
                }
                if ok {
                    want[mask.count_ones() as usize] += 1;
                }
            }
            while want.len() > 1 && *want.last().unwrap() == 0 {
                want.pop();
            }
            let mut got: Vec<u32> = count_matching_on_tree::<i64, ac_library::Mod998244353>(&g)
                .iter()
                .map(|x| x.val())
                .collect();
            while got.len() > 1 && *got.last().unwrap() == 0 {
                got.pop();
            }
            assert_eq!(got, want);
        }
    }

    #[test]
    fn bfs_numbering_and_contour_match_naive() {
        for _ in 0..300 {
            let n = 1 + rng(25) as usize;
            let g = rand_tree(n, 1);
            let dist = all_dist(&g, false);
            let root = rng(n as u64) as usize;
            let bn = BfsNumbering::new(&g, root);
            let tree = Tree::new(&g, root);
            for v in 0..n {
                assert_eq!(bn.order[bn.id[v]], v);
                assert_eq!(bn.depth[v], tree.depth[v]);
            }
            for _ in 0..20 {
                let v = rng(n as u64) as usize;
                let dep = bn.depth[v] + rng(5) as usize;
                let (l, r) = bn.calc_range(v, dep);
                let mut got: Vec<usize> = (l..r).map(|i| bn.order[i]).collect();
                got.sort();
                let want: Vec<usize> = (0..n)
                    .filter(|&u| tree.in_subtree(u, v) && tree.depth[u] == dep)
                    .collect();
                assert_eq!(got, want);
                let rad = rng(6) as usize;
                let mut got: Vec<usize> = bn
                    .disk_range(v, rad)
                    .iter()
                    .flat_map(|&(l, r)| l..r)
                    .map(|i| bn.order[i])
                    .collect();
                got.sort();
                let want: Vec<usize> = (0..n).filter(|&u| dist[v][u] <= rad as i64).collect();
                assert_eq!(got, want);
            }
            // contour: 点加算・距離 [l, r) の和
            let cq = ContourQueryRange::new(&g);
            let mut dat = vec![0i64; cq.size()];
            let mut w = vec![0i64; n];
            for _ in 0..40 {
                let (v, x) = (rng(n as u64) as usize, rng(10) as i64);
                w[v] += x;
                for i in cq.get_indices(v) {
                    dat[i] += x;
                }
                let v = rng(n as u64) as usize;
                let (a, b) = (rng(8) as usize, rng(8) as usize);
                let (l, r) = (a.min(b), a.max(b));
                let got: i64 = cq
                    .get_contour_range(v, l, r)
                    .iter()
                    .map(|&(a, b)| dat[a..b].iter().sum::<i64>())
                    .sum();
                let want: i64 = (0..n)
                    .filter(|&u| u != v && (l as i64) <= dist[v][u] && dist[v][u] < r as i64)
                    .map(|u| w[u])
                    .sum();
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn fundamental_cut_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(15) as usize;
            let g = rand_tree(n, 1);
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let m = rng(10) as usize;
            let pairs: Vec<(usize, usize, bool)> = (0..m)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rng(2) == 0))
                .collect();
            let mut on: Vec<bool> = pairs.iter().map(|p| p.2).collect();
            let mut fc = FundamentalCut::new(&tree, &pairs);
            for _ in 0..40 {
                if m > 0 {
                    let i = rng(m as u64) as usize;
                    if rng(2) == 0 {
                        on[i] = true;
                        fc.set_on(i);
                    } else {
                        on[i] = false;
                        fc.set_off(i);
                    }
                }
                let v = rng(n as u64) as usize;
                let sep = |i: usize| on[i] && (tree.in_subtree(pairs[i].0, v) != tree.in_subtree(pairs[i].1, v));
                match fc.query(v) {
                    None => assert!((0..m).all(|i| !sep(i))),
                    Some(i) => assert!(sep(i)),
                }
            }
        }
    }

    #[test]
    fn tree_abelian_group_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(15) as usize;
            let g = rand_tree(n, 1);
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let mut wv: Vec<i64> = (0..n).map(|_| rng(20) as i64 - 10).collect();
            let mut we: Vec<i64> = (0..n.saturating_sub(1)).map(|_| rng(20) as i64 - 10).collect();
            let mut tv = TreeAbelianGroup::<i64, Additive<i64>, false, true, true>::new(&tree, |v| wv[v]);
            let mut te = TreeAbelianGroup::<i64, Additive<i64>, true, true, true>::new(&tree, |e| we[e]);
            for _ in 0..40 {
                let (v, x) = (rng(n as u64) as usize, rng(20) as i64 - 10);
                wv[v] += x;
                tv.add(v, &x);
                if n > 1 {
                    let e = rng(n as u64 - 1) as usize;
                    we[e] += x;
                    te.add(e, &x);
                }
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let path = tree.restore_path(a, b);
                assert_eq!(tv.prod_path(a, b), path.iter().map(|&v| wv[v]).sum::<i64>());
                let es: i64 = path
                    .windows(2)
                    .map(|w| {
                        if tree.parent[w[0]] == Some(w[1]) {
                            we[tree.v_to_e[w[0]].unwrap()]
                        } else {
                            we[tree.v_to_e[w[1]].unwrap()]
                        }
                    })
                    .sum();
                assert_eq!(te.prod_path(a, b), es);
                // 部分木
                let sub: Vec<usize> = (0..n).filter(|&u| tree.in_subtree(u, a)).collect();
                assert_eq!(tv.prod_subtree(a, None), sub.iter().map(|&u| wv[u]).sum::<i64>());
                assert_eq!(
                    te.prod_subtree(a, None),
                    sub.iter()
                        .filter(|&&u| u != a)
                        .map(|&u| we[tree.v_to_e[u].unwrap()])
                        .sum::<i64>()
                );
                // 根を b にしたときの a の部分木
                let want: i64 = (0..n)
                    .filter(|&u| a == b || tree.restore_path(b, u).contains(&a))
                    .map(|u| wv[u])
                    .sum();
                assert_eq!(tv.prod_subtree(a, Some(b)), want);
            }
        }
    }

    #[test]
    fn static_tree_monoid_matches_naive() {
        type A = Affine<Mint>;
        for _ in 0..300 {
            let n = 1 + rng(15) as usize;
            let g = rand_tree(n, 1);
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let wv: Vec<(Mint, Mint)> = (0..n).map(|_| ((1 + rng(9)).into(), rng(100).into())).collect();
            let we: Vec<(Mint, Mint)> = (0..n.saturating_sub(1))
                .map(|_| ((1 + rng(9)).into(), rng(100).into()))
                .collect();
            let tv = StaticTreeMonoid::<i64, A, false>::new(&tree, |v| wv[v]);
            let te = StaticTreeMonoid::<i64, A, true>::new(&tree, |e| we[e]);
            let cnt_v = StaticTreeMonoid::<i64, Additive<i64>, false>::new(&tree, |_| 1);
            let cnt_e = StaticTreeMonoid::<i64, Additive<i64>, true>::new(&tree, |_| 1);
            for _ in 0..40 {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let path = tree.restore_path(a, b);
                let want = path
                    .iter()
                    .fold(A::identity(), |acc, &v| A::binary_operation(&acc, &wv[v]));
                assert_eq!(tv.prod_path(a, b), want);
                let want = path.windows(2).fold(A::identity(), |acc, w| {
                    let e = if tree.parent[w[0]] == Some(w[1]) {
                        tree.v_to_e[w[0]].unwrap()
                    } else {
                        tree.v_to_e[w[1]].unwrap()
                    };
                    A::binary_operation(&acc, &we[e])
                });
                assert_eq!(te.prod_path(a, b), want);
                // 個数が k 以下でいられる最後の頂点
                let k = rng(n as u64 + 2) as i64;
                assert_eq!(
                    cnt_v.max_path(|&c| c <= k, a, b),
                    if k == 0 {
                        None
                    } else {
                        Some(path[(k as usize).min(path.len()) - 1])
                    }
                );
                assert_eq!(
                    cnt_e.max_path(|&c| c <= k, a, b),
                    Some(path[(k as usize).min(path.len() - 1)])
                );
                assert_eq!(cnt_v.prod_subtree(a), tree.subtree_size(a) as i64);
                assert_eq!(cnt_e.prod_subtree(a), tree.subtree_size(a) as i64 - 1);
            }
        }
    }
}
