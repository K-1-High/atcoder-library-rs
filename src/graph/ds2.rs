//! 移植元: https://maspypy.github.io/library/graph/ds/grid_decremental_connectivity.hpp
//! ほか incremental_bridge_connectivity.hpp, incremental_centroid.hpp, mo_on_tree.hpp,
//! range_edge_connected_component_query.hpp, remove_one_edge_connectivity.hpp,
//! remove_one_vertex_connectivity.hpp, rolling_hash_on_tree.hpp, tree_wavelet_matrix.hpp

use crate::ds::fastset::FastSet;
use crate::ds::fenwick_misc::FenwickTree01;
use crate::ds::mo::Mo;
use crate::ds::wavelet_matrix::CompressedWaveletMatrix;
use crate::graph::base::Graph;
use crate::graph::ds1::TreeAbelianGroup;
use crate::graph::link_cut_tree::LinkCutTree;
use crate::graph::tree::Tree;
use crate::modint::modint61::ModInt61;
use crate::random::rng;
use ac_library::{Additive, Dsu, Min, Monoid};
use std::collections::VecDeque;
use std::ops::{Add, Sub};

// region: GridDecrementalConnectivity
/// H × W のマス目で、隣り合うマスの間の辺を切っていく。マスの連結成分の番号と大きさを保つ。
/// 切ったときに成分が分かれるかどうかは、格子点(双対グラフ)の UnionFind で判定し、
/// 分かれるときは両側から同時に BFS して小さいほうを新しい成分にする(全体で O(HW log HW))。
pub struct GridDecrementalConnectivity {
    h: usize,
    w: usize,
    pub n_comp: usize,
    /// マスの成分番号
    comp: Vec<usize>,
    /// 成分の大きさ
    pub sz: Vec<usize>,
    /// 縦線 (x, y): マス (x, y-1) と (x, y) の間。横線 (x, y): マス (x-1, y) と (x, y) の間。切ってあれば true
    tate: Vec<bool>,
    yoko: Vec<bool>,
    dual_uf: Dsu,
    bfs_time: u32,
    vis: Vec<u32>,
}

impl GridDecrementalConnectivity {
    pub fn new(h: usize, w: usize) -> Self {
        let mut s = GridDecrementalConnectivity {
            h,
            w,
            n_comp: 1,
            comp: vec![0; h * w],
            sz: vec![h * w],
            tate: vec![false; h * (w + 1)],
            yoko: vec![false; (h + 1) * w],
            dual_uf: Dsu::new((h + 1) * (w + 1)),
            bfs_time: 0,
            vis: vec![0; h * w],
        };
        // 外周は最初から切ってある
        for x in 0..h {
            s.dual_uf.merge(s.dual_idx(x, 0), s.dual_idx(x + 1, 0));
            s.dual_uf.merge(s.dual_idx(x, w), s.dual_idx(x + 1, w));
            s.tate[x * (w + 1)] = true;
            s.tate[x * (w + 1) + w] = true;
        }
        for y in 0..w {
            s.dual_uf.merge(s.dual_idx(0, y), s.dual_idx(0, y + 1));
            s.dual_uf.merge(s.dual_idx(h, y), s.dual_idx(h, y + 1));
            s.yoko[y] = true;
            s.yoko[h * w + y] = true;
        }
        s
    }

    fn dual_idx(&self, x: usize, y: usize) -> usize {
        (self.w + 1) * x + y
    }

    /// マス (x, y) の成分番号。
    pub fn get(&self, x: usize, y: usize) -> usize {
        self.comp[x * self.w + y]
    }

    /// 隣り合う 2 マスの間をまだ通れるか。
    pub fn can_go(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> bool {
        let ((x1, y1), (x2, y2)) = if x1 + y1 > x2 + y2 {
            ((x2, y2), (x1, y1))
        } else {
            ((x1, y1), (x2, y2))
        };
        if x1 == x2 && y2 == y1 + 1 {
            !self.tate[x1 * (self.w + 1) + y1 + 1]
        } else {
            assert!(y1 == y2 && x2 == x1 + 1);
            !self.yoko[(x1 + 1) * self.w + y1]
        }
    }

    /// 隣り合う 2 マス(いまは同じ成分)の間を切る。
    pub fn cut(&mut self, x1: usize, y1: usize, x2: usize, y2: usize) {
        assert!(self.get(x1, y1) == self.get(x2, y2) && self.can_go(x1, y1, x2, y2));
        let ((x1, y1), (x2, y2)) = if x1 + y1 > x2 + y2 {
            ((x2, y2), (x1, y1))
        } else {
            ((x1, y1), (x2, y2))
        };
        let (p, q) = if x1 == x2 {
            self.tate[x1 * (self.w + 1) + y1 + 1] = true;
            (self.dual_idx(x1, y1 + 1), self.dual_idx(x1 + 1, y1 + 1))
        } else {
            self.yoko[(x1 + 1) * self.w + y1] = true;
            (self.dual_idx(x1 + 1, y1), self.dual_idx(x1 + 1, y1 + 1))
        };
        if !self.dual_uf.same(p, q) {
            // 切れ目がまだ閉じていない
            self.dual_uf.merge(p, q);
            return;
        }
        // 両側から 1 歩ずつ BFS し、先に尽きたほうを新しい成分にする
        self.bfs_time += 1;
        let t = self.bfs_time;
        let mut que = [vec![(x1, y1)], vec![(x2, y2)]];
        let mut ptr = [0usize; 2];
        self.vis[x1 * self.w + y1] = t;
        self.vis[x2 * self.w + y2] = t;
        let small = loop {
            if ptr[0] == que[0].len() {
                break 0;
            }
            if ptr[1] == que[1].len() {
                break 1;
            }
            for s in [1, 0] {
                let (x, y) = que[s][ptr[s]];
                ptr[s] += 1;
                for (dx, dy) in [(1i64, 0i64), (0, 1), (-1, 0), (0, -1)] {
                    let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                    if xx < 0 || yy < 0 || xx >= self.h as i64 || yy >= self.w as i64 {
                        continue;
                    }
                    let (xx, yy) = (xx as usize, yy as usize);
                    if self.vis[xx * self.w + yy] < t && self.can_go(x, y, xx, yy) {
                        self.vis[xx * self.w + yy] = t;
                        que[s].push((xx, yy));
                    }
                }
            }
        };
        let now = self.comp[que[small][0].0 * self.w + que[small][0].1];
        let id = self.sz.len();
        self.sz[now] -= que[small].len();
        for &(x, y) in &que[small] {
            self.comp[x * self.w + y] = id;
        }
        self.sz.push(que[small].len());
        self.n_comp += 1;
    }
}
// endregion

// region: IncrementalBridgeConnectivity
/// 辺を足していくグラフの、連結成分と二辺連結成分(橋で分かれる成分)を保つ。O((N + Q) log N)。
pub struct IncrementalBridgeConnectivity {
    uf: Dsu,
    uf_bridge: Dsu,
    n_comp: usize,
    n_comp_bridge: usize,
    /// 二辺連結成分を縮約した森での親(成分の代表から、親の成分の中の 1 頂点へ)
    par: Vec<usize>,
    vis: Vec<usize>,
    time: usize,
}

impl IncrementalBridgeConnectivity {
    const NIL: usize = usize::MAX;

    pub fn new(n: usize) -> Self {
        IncrementalBridgeConnectivity {
            uf: Dsu::new(n),
            uf_bridge: Dsu::new(n),
            n_comp: n,
            n_comp_bridge: n,
            par: vec![Self::NIL; n],
            vis: vec![Self::NIL; n],
            time: 0,
        }
    }

    pub fn add_edge(&mut self, a: usize, b: usize) {
        let (mut a, mut b) = (self.uf_bridge.leader(a), self.uf_bridge.leader(b));
        if a == b {
            return;
        }
        if !self.uf.same(a, b) {
            // 橋になる。小さいほうの木の根を付け替えてつなぐ
            if self.uf.size(a) < self.uf.size(b) {
                std::mem::swap(&mut a, &mut b);
            }
            self.make_root(b);
            self.par[b] = a;
            self.uf.merge(a, b);
            self.n_comp -= 1;
            return;
        }
        // 閉路ができる。森の上の a - b のパスにある成分が 1 つになる
        let t = self.time;
        self.time += 1;
        let (mut path_p, mut path_q) = (vec![], vec![]);
        let (mut p, mut q) = (a, b);
        let lca = loop {
            if p != Self::NIL {
                if self.vis[p] == t {
                    break p;
                }
                path_p.push(p);
                self.vis[p] = t;
                p = self.par[p];
                if p != Self::NIL {
                    p = self.uf_bridge.leader(p);
                }
            }
            if q != Self::NIL {
                if self.vis[q] == t {
                    break q;
                }
                path_q.push(q);
                self.vis[q] = t;
                q = self.par[q];
                if q != Self::NIL {
                    q = self.uf_bridge.leader(q);
                }
            }
        };
        let lca_par = self.par[lca];
        for path in [path_p, path_q] {
            for i in path {
                if !self.uf_bridge.same(i, a) {
                    self.uf_bridge.merge(i, a);
                    self.n_comp_bridge -= 1;
                }
                if i == lca {
                    break;
                }
            }
        }
        let r = self.uf_bridge.leader(a);
        self.par[r] = lca_par;
    }

    /// 森の上で、成分の代表 v を根にする。
    fn make_root(&mut self, mut v: usize) {
        let mut ch = Self::NIL;
        while v != Self::NIL {
            let mut p = self.par[v];
            if p != Self::NIL {
                p = self.uf_bridge.leader(p);
            }
            self.par[v] = ch;
            ch = v;
            v = p;
        }
    }

    pub fn count_bridges(&self) -> usize {
        self.n_comp_bridge - self.n_comp
    }

    /// 連結成分の個数。
    pub fn count_components(&self) -> usize {
        self.n_comp
    }

    pub fn connected(&mut self, a: usize, b: usize) -> bool {
        self.uf.same(a, b)
    }

    /// 同じ二辺連結成分にあるか(辺を 1 本消しても連結なままか)。
    pub fn two_edge_connected(&mut self, a: usize, b: usize) -> bool {
        self.uf_bridge.same(a, b)
    }

    /// v を含む二辺連結成分の頂点数。橋の両側の大きさの積を数えるときに使う。
    pub fn two_edge_size(&mut self, v: usize) -> usize {
        self.uf_bridge.size(v)
    }
}
// endregion

// region: IncrementalCentroid requires=TreeAbelianGroup,FastSet
/// 木は固定で、頂点の重みを 1 ずつ足していくときの重み付き重心を保つ。1 回 O(log N)。
pub struct IncrementalCentroid<'a, T> {
    tree: &'a Tree<T>,
    /// 重心。どの隣接方向の重みも全体の半分以下
    pub cent: usize,
    /// 重心から見て最も重い方向の (隣の頂点, 重み)。重みが 0 のときの頂点に意味は無い
    pub max_subtree: (usize, i64),
    pub wt_sum: i64,
    ta: TreeAbelianGroup<'a, T, Additive<i64>, false, false, true>,
    ss: FastSet,
}

impl<'a, T> IncrementalCentroid<'a, T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    pub fn new(tree: &'a Tree<T>) -> Self {
        IncrementalCentroid {
            tree,
            cent: 0,
            max_subtree: (0, 0),
            wt_sum: 0,
            ta: TreeAbelianGroup::new(tree, |_| 0),
            ss: FastSet::new(tree.n),
        }
    }

    /// 重心から見て v のある方向の重み。
    fn get_subtree_wt(&self, v: usize) -> i64 {
        let t = self.tree;
        if t.in_subtree(v, self.cent) {
            self.ta.prod_subtree(t.jump(self.cent, v, 1).unwrap(), None)
        } else {
            self.wt_sum - self.ta.prod_subtree(self.cent, None)
        }
    }

    /// 重みのある頂点だけの圧縮木の上で、重心から v の方向へ 1 つ進んだ頂点。
    fn move_to(&self, v: usize) -> usize {
        let t = self.tree;
        let n = t.n;
        if t.in_subtree(v, self.cent) {
            let a = t.jump(self.cent, v, 1).unwrap();
            let (l, r) = (t.lid[a], t.rid[a]);
            let (l, r) = (self.ss.next(l).unwrap(), self.ss.prev(r - 1).unwrap());
            return t.lca(t.order[l], t.order[r]);
        }
        let (l, r) = (t.lid[self.cent], t.rid[self.cent]);
        let mut x = v;
        let mut cand = vec![self.ss.next(0)];
        if 1 < l {
            cand.push(self.ss.prev(l - 1));
        }
        if r + 1 < n {
            cand.push(self.ss.next(r));
        }
        cand.push(self.ss.prev(n - 1));
        for idx in cand.into_iter().flatten() {
            if l <= idx && idx < r {
                continue;
            }
            x = t.meet(x, t.order[idx], self.cent);
        }
        x
    }

    /// 頂点 v の重みを 1 増やす。
    pub fn add(&mut self, v: usize) {
        let t = self.tree;
        self.ss.insert(t.lid[v]);
        self.ta.add(v, &1);
        self.wt_sum += 1;
        if v == self.cent {
            return;
        }
        let wt = self.get_subtree_wt(v);
        if self.max_subtree.1 < wt {
            self.max_subtree = (t.jump(self.cent, v, 1).unwrap(), wt);
        }
        if 2 * wt <= self.wt_sum {
            return;
        }
        let to = self.move_to(v);
        self.max_subtree = (t.jump(to, self.cent, 1).unwrap(), wt - 1);
        self.cent = to;
    }
}
// endregion

// region: MoOnTree requires=Tree,Mo
/// 木の上の Mo が状態に指示する操作(頂点を数える版)。いまのパスの先頭・末尾に頂点を足す / 取る。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MoTreeOp {
    /// 最初に 1 回。パスは根だけ
    Init(usize),
    AddLeft(usize),
    AddRight(usize),
    RemoveLeft(usize),
    RemoveRight(usize),
    Query(usize),
}

/// 辺を数える版。(frm, to) はパスの向きに沿った辺。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MoTreeEdgeOp {
    Init(usize),
    AddLeft(usize, usize),
    AddRight(usize, usize),
    RemoveLeft(usize, usize),
    RemoveRight(usize, usize),
    Query(usize),
}

/// 木のパスのクエリを Mo で処理する。パスの両端を 1 頂点ずつ動かす操作に直す。
/// `ORIENTED = false` なら、パスの向きは問わない(u, v を入れ替えることがある)。
pub struct MoOnTree<'a, T, const ORIENTED: bool> {
    tree: &'a Tree<T>,
    lr: Vec<(usize, usize)>,
}

impl<'a, T, const ORIENTED: bool> MoOnTree<'a, T, ORIENTED>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    pub fn new(tree: &'a Tree<T>) -> Self {
        MoOnTree { tree, lr: vec![] }
    }

    /// パス u → v のクエリを足す。
    pub fn add(&mut self, u: usize, v: usize) {
        let t = self.tree;
        let (u, v) = if !ORIENTED && t.lid[u] > t.lid[v] {
            (v, u)
        } else {
            (u, v)
        };
        self.lr.push((t.elid(u) + 1, t.elid(v) + 1));
    }

    /// Euler tour の位置 i をまたぐと、パスの端が (frm → to) の辺 1 本ぶん動く。
    fn run(
        &self,
        mut flip_left: impl FnMut(usize, usize, usize),
        mut flip_right: impl FnMut(usize, usize, usize),
        mut query: impl FnMut(usize),
    ) {
        let t = self.tree;
        let n = t.n;
        let mut mo = Mo::new();
        for &(l, r) in &self.lr {
            mo.add(l, r);
        }
        let (mut frm, mut to, mut idx) = (vec![0; 2 * n], vec![0; 2 * n], vec![0; 2 * n]);
        for v in 0..n {
            let (a, b) = (t.elid(v), t.erid(v));
            let p = t.parent[v].unwrap_or(usize::MAX);
            (frm[a], to[a], idx[a]) = (p, v, v);
            (frm[b], to[b], idx[b]) = (v, p, v);
        }
        let (mut l, mut r) = (1, 1);
        for q in mo.order() {
            let (nl, nr) = self.lr[q];
            while l > nl {
                l -= 1;
                flip_left(frm[l], to[l], idx[l]);
            }
            while r < nr {
                flip_right(frm[r], to[r], idx[r]);
                r += 1;
            }
            while l < nl {
                flip_left(frm[l], to[l], idx[l]);
                l += 1;
            }
            while r > nr {
                r -= 1;
                flip_right(frm[r], to[r], idx[r]);
            }
            query(q);
        }
    }

    /// 頂点を数える版。
    pub fn calc_vertex(&self, f: impl FnMut(MoTreeOp)) {
        let n = self.tree.n;
        let root = self.tree.order[0];
        let st = std::cell::RefCell::new((f, vec![false; n], VecDeque::from([root])));
        (st.borrow_mut().0)(MoTreeOp::Init(root));
        self.run(
            |a, b, c| {
                let (f, cnt, path) = &mut *st.borrow_mut();
                if !cnt[c] {
                    let v = path[0] ^ a ^ b;
                    path.push_front(v);
                    f(MoTreeOp::AddLeft(v));
                } else {
                    let v = path.pop_front().unwrap();
                    f(MoTreeOp::RemoveLeft(v));
                }
                cnt[c] ^= true;
            },
            |a, b, c| {
                let (f, cnt, path) = &mut *st.borrow_mut();
                if !cnt[c] {
                    let v = path[path.len() - 1] ^ a ^ b;
                    path.push_back(v);
                    f(MoTreeOp::AddRight(v));
                } else {
                    let v = path.pop_back().unwrap();
                    f(MoTreeOp::RemoveRight(v));
                }
                cnt[c] ^= true;
            },
            |q| (st.borrow_mut().0)(MoTreeOp::Query(q)),
        );
    }

    /// 辺を数える版。
    pub fn calc_edge(&self, f: impl FnMut(MoTreeEdgeOp)) {
        let n = self.tree.n;
        let root = self.tree.order[0];
        let st = std::cell::RefCell::new((f, vec![false; n], VecDeque::from([root])));
        (st.borrow_mut().0)(MoTreeEdgeOp::Init(root));
        self.run(
            |a, b, c| {
                let (f, cnt, path) = &mut *st.borrow_mut();
                if !cnt[c] {
                    let v = path[0] ^ a ^ b;
                    path.push_front(v);
                    f(MoTreeEdgeOp::AddLeft(v, v ^ a ^ b));
                } else {
                    let v = path.pop_front().unwrap();
                    f(MoTreeEdgeOp::RemoveLeft(v, v ^ a ^ b));
                }
                cnt[c] ^= true;
            },
            |a, b, c| {
                let (f, cnt, path) = &mut *st.borrow_mut();
                if !cnt[c] {
                    let v = path[path.len() - 1] ^ a ^ b;
                    path.push_back(v);
                    f(MoTreeEdgeOp::AddRight(v ^ a ^ b, v));
                } else {
                    let v = path.pop_back().unwrap();
                    f(MoTreeEdgeOp::RemoveRight(v ^ a ^ b, v));
                }
                cnt[c] ^= true;
            },
            |q| (st.borrow_mut().0)(MoTreeEdgeOp::Query(q)),
        );
    }
}
// endregion

// region: RangeEdgeConnectedComponentQuery requires=Graph,LinkCutTree,FenwickTree01
/// 無向グラフの辺のうち番号が [l, r) のものだけを使ったときの連結成分数を、まとめて答える。
/// 右端を伸ばしながら「辺番号の最小が最大になる全域森」を Link-Cut Tree で保ち、
/// 森に残っている辺のうち番号が l 以上のものを数える。O((M + Q) log N)。
pub struct RangeEdgeConnectedComponentQuery<'a, T> {
    g: &'a Graph<T, false>,
    query: Vec<(usize, usize)>,
}

impl<'a, T: Copy> RangeEdgeConnectedComponentQuery<'a, T> {
    pub fn new(g: &'a Graph<T, false>) -> Self {
        RangeEdgeConnectedComponentQuery { g, query: vec![] }
    }

    pub fn add_query(&mut self, l: usize, r: usize) {
        assert!(l <= r && r <= self.g.m());
        self.query.push((l, r));
    }

    pub fn calc(&self) -> Vec<usize> {
        let (n, m) = (self.g.n(), self.g.m());
        // 頂点 0..n と、辺 i を表す頂点 n + i。辺の頂点に番号を載せて、パス上の最小を取る
        let mut lct = LinkCutTree::<Min<i64>>::new(n + m);
        let mut ans = vec![n; self.query.len()];
        let mut qid: Vec<Vec<usize>> = vec![vec![]; m];
        for (q, &(_, r)) in self.query.iter().enumerate() {
            if r > 0 {
                qid[r - 1].push(q);
            }
        }
        let mut bit = FenwickTree01::new(m);
        for i in 0..m {
            let e = self.g.edges()[i];
            let (a, b) = (e.frm, e.to);
            if a != b {
                if lct.get_root(a) == lct.get_root(b) {
                    // 閉路ができるので、パス上で最も古い辺を外す
                    let k = lct.prod_path(a, b) as usize;
                    let old = self.g.edges()[k];
                    bit.remove(k);
                    lct.cut(old.frm, n + k);
                    lct.cut(old.to, n + k);
                }
                lct.set(n + i, i as i64);
                lct.link(a, n + i);
                lct.link(b, n + i);
                bit.add(i);
            }
            for &q in &qid[i] {
                let (l, r) = self.query[q];
                ans[q] = n - bit.sum(l, r);
            }
        }
        ans
    }
}
// endregion

// region: RemoveOneConnectivity requires=Graph
/// 無向グラフから辺を 1 本消したときの、連結かどうか・連結成分数・成分の大きさを答える。
pub struct RemoveOneEdgeConnectivity {
    n_comp_base: usize,
    /// 辺の両端。DFS 木で下にあるほうを後ろにしてある
    edge: Vec<(usize, usize)>,
    root: Vec<usize>,
    lid: Vec<usize>,
    rid: Vec<usize>,
    pub bridge: Vec<bool>,
}

impl RemoveOneEdgeConnectivity {
    pub fn new<T: Copy>(g: &Graph<T, false>) -> Self {
        let (n, m) = (g.n(), g.m());
        const NIL: usize = usize::MAX;
        let mut root = vec![NIL; n];
        let (mut lid, mut rid, mut low) = (vec![0; n], vec![0; n], vec![0; n]);
        let mut bridge = vec![false; m];
        let mut n_comp_base = 0;
        let mut p = 0;
        for r in 0..n {
            if root[r] != NIL {
                continue;
            }
            n_comp_base += 1;
            root[r] = r;
            lid[r] = p;
            low[r] = p;
            p += 1;
            // (頂点, 親への辺, 次に見る辺)
            let mut st = vec![(r, NIL, 0usize)];
            while let Some(top) = st.last_mut() {
                let (v, last_e) = (top.0, top.1);
                if top.2 == g[v].len() {
                    rid[v] = p;
                    st.pop();
                    if let Some(par) = st.last() {
                        let u = par.0;
                        low[u] = low[u].min(low[v]);
                        bridge[last_e] = low[v] == lid[v];
                    }
                    continue;
                }
                let e = g[v][top.2];
                top.2 += 1;
                if e.id == last_e {
                    continue;
                }
                if root[e.to] == NIL {
                    root[e.to] = root[v];
                    lid[e.to] = p;
                    low[e.to] = p;
                    p += 1;
                    st.push((e.to, e.id, 0));
                } else {
                    low[v] = low[v].min(lid[e.to]);
                }
            }
        }
        let mut s = RemoveOneEdgeConnectivity {
            n_comp_base,
            edge: g.edges().iter().map(|e| (e.frm, e.to)).collect(),
            root,
            lid,
            rid,
            bridge,
        };
        for i in 0..m {
            let (a, b) = s.edge[i];
            if s.in_subtree(a, b) {
                s.edge[i] = (b, a);
            }
        }
        s
    }

    fn in_subtree(&self, a: usize, b: usize) -> bool {
        self.lid[b] <= self.lid[a] && self.lid[a] < self.rid[b]
    }

    fn subtree_size(&self, v: usize) -> usize {
        self.rid[v] - self.lid[v]
    }

    /// 辺 eid を消したときの連結成分数。
    pub fn n_comp(&self, eid: usize) -> usize {
        self.n_comp_base + self.bridge[eid] as usize
    }

    /// 辺 eid を消したとき、u と v が連結か。
    pub fn is_connected(&self, eid: usize, u: usize, v: usize) -> bool {
        if self.root[u] != self.root[v] {
            return false;
        }
        if !self.bridge[eid] {
            return true;
        }
        let b = self.edge[eid].1;
        self.in_subtree(u, b) == self.in_subtree(v, b)
    }

    /// 辺 eid を消したときの、v を含む連結成分の大きさ。
    pub fn size(&self, eid: usize, v: usize) -> usize {
        let r = self.root[v];
        let (a, b) = self.edge[eid];
        if !self.bridge[eid] || self.root[a] != r {
            return self.subtree_size(r);
        }
        if self.in_subtree(v, b) {
            self.subtree_size(b)
        } else {
            self.subtree_size(r) - self.subtree_size(b)
        }
    }
}

/// 無向グラフから頂点を 1 つ消したときの、連結かどうか・連結成分数・成分の大きさを答える。
pub struct RemoveOneVertexConnectivity {
    root: Vec<usize>,
    lid: Vec<usize>,
    rid: Vec<usize>,
    low: Vec<usize>,
    /// DFS 木の子(lid の昇順)
    ch: Vec<Vec<usize>>,
    /// v を消したときの、v の親側の成分の大きさと、連結成分数
    rm_sz: Vec<usize>,
    rm_comp: Vec<usize>,
}

impl RemoveOneVertexConnectivity {
    pub fn new<T: Copy>(g: &Graph<T, false>) -> Self {
        let n = g.n();
        const NIL: usize = usize::MAX;
        let mut root = vec![NIL; n];
        let (mut lid, mut rid, mut low) = (vec![0; n], vec![0; n], vec![0; n]);
        let mut ch: Vec<Vec<usize>> = vec![vec![]; n];
        let mut n_comp_base = 0;
        let mut p = 0;
        for r in 0..n {
            if root[r] != NIL {
                continue;
            }
            n_comp_base += 1;
            root[r] = r;
            lid[r] = p;
            low[r] = p;
            p += 1;
            let mut st = vec![(r, NIL, 0usize)];
            while let Some(top) = st.last_mut() {
                let (v, last_e) = (top.0, top.1);
                if top.2 == g[v].len() {
                    rid[v] = p;
                    st.pop();
                    if let Some(par) = st.last() {
                        low[par.0] = low[par.0].min(low[v]);
                    }
                    continue;
                }
                let e = g[v][top.2];
                top.2 += 1;
                if e.id == last_e {
                    continue;
                }
                if root[e.to] == NIL {
                    root[e.to] = root[v];
                    ch[v].push(e.to);
                    lid[e.to] = p;
                    low[e.to] = p;
                    p += 1;
                    st.push((e.to, e.id, 0));
                } else {
                    low[v] = low[v].min(lid[e.to]);
                }
            }
        }
        let mut rm_sz = vec![0; n];
        let mut rm_comp = vec![n_comp_base; n];
        for v in 0..n {
            if root[v] == v {
                // 根を消すと、子の数だけ成分ができる(子が無ければ 1 つ減る)
                rm_comp[v] = rm_comp[v] + ch[v].len() - 1;
            } else {
                rm_sz[v] = rid[root[v]] - lid[root[v]] - 1;
                for &c in &ch[v] {
                    if low[c] >= lid[v] {
                        rm_sz[v] -= rid[c] - lid[c];
                        rm_comp[v] += 1;
                    }
                }
            }
        }
        RemoveOneVertexConnectivity {
            root,
            lid,
            rid,
            low,
            ch,
            rm_sz,
            rm_comp,
        }
    }

    fn in_subtree(&self, a: usize, b: usize) -> bool {
        self.lid[b] <= self.lid[a] && self.lid[a] < self.rid[b]
    }

    fn subtree_size(&self, v: usize) -> usize {
        self.rid[v] - self.lid[v]
    }

    /// r の子のうち、v を部分木に含むもの。
    fn jump(&self, r: usize, v: usize) -> usize {
        let k = self.ch[r].partition_point(|&c| self.lid[c] <= self.lid[v]);
        self.ch[r][k - 1]
    }

    /// 頂点 rm を消したときの連結成分数。
    pub fn n_comp(&self, rm: usize) -> usize {
        self.rm_comp[rm]
    }

    /// 頂点 rm を消したとき、u と v(どちらも rm ではない)が連結か。
    pub fn is_connected(&self, rm: usize, u: usize, v: usize) -> bool {
        assert!(u != rm && v != rm);
        if self.root[u] != self.root[v] {
            return false;
        }
        if self.root[u] != self.root[rm] {
            return true;
        }
        // rm の下にあって、rm を通らないと上へ出られない子の部分木にいるなら、その子で区別する
        let cut_child = |x: usize| -> Option<usize> {
            if !self.in_subtree(x, rm) {
                return None;
            }
            let c = self.jump(rm, x);
            (self.low[c] >= self.lid[rm]).then_some(c)
        };
        cut_child(u) == cut_child(v)
    }

    /// 頂点 rm を消したときの、v(rm ではない)を含む連結成分の大きさ。
    pub fn size(&self, rm: usize, v: usize) -> usize {
        assert!(rm != v);
        if self.root[v] != self.root[rm] {
            return self.subtree_size(self.root[v]);
        }
        if rm == self.root[v] {
            return self.subtree_size(self.jump(rm, v));
        }
        if !self.in_subtree(v, rm) {
            return self.rm_sz[rm];
        }
        let c = self.jump(rm, v);
        if self.lid[rm] <= self.low[c] {
            self.subtree_size(c)
        } else {
            self.rm_sz[rm]
        }
    }
}
// endregion

// region: RollingHashOnTree requires=Tree,ModInt61,Rng
/// 木の頂点(`EDGE = true` なら辺)に文字が 1 つずつ書いてあるとき、パスに沿って読んだ文字列のハッシュ・LCP・大小比較を答える。
/// 文字は書き換えられない。
pub struct RollingHashOnTree<'a, T, const EDGE: bool> {
    tree: &'a Tree<T>,
    pub base: ModInt61,
    dat: Vec<u64>,
    /// dp1[v]: 根から v へ読んだハッシュ。dp2[v]: Σ base^(深さ) × 文字
    dp1: Vec<ModInt61>,
    dp2: Vec<ModInt61>,
    pow: Vec<ModInt61>,
    ipow: Vec<ModInt61>,
}

impl<'a, T, const EDGE: bool> RollingHashOnTree<'a, T, EDGE>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    /// `f(i)` は頂点 i(`EDGE` なら辺 id i)の文字。`base` が `None` なら乱数で決める。
    pub fn new(tree: &'a Tree<T>, f: impl Fn(usize) -> u64, base: Option<ModInt61>) -> Self {
        let n = tree.n;
        let base = base.unwrap_or_else(|| ModInt61::new(1 + rng(ModInt61::MOD - 1)));
        let mut dat = vec![0u64; n];
        for v in 0..n {
            if EDGE {
                if let Some(e) = tree.v_to_e[v] {
                    dat[v] = f(e);
                }
            } else {
                dat[v] = f(v);
            }
        }
        let ibase = base.inv().unwrap();
        let (mut pow, mut ipow) = (vec![ModInt61::new(1); n + 1], vec![ModInt61::new(1); n + 1]);
        for i in 1..=n {
            pow[i] = pow[i - 1] * base;
            ipow[i] = ipow[i - 1] * ibase;
        }
        let (mut dp1, mut dp2) = (vec![ModInt61::new(0); n], vec![ModInt61::new(0); n]);
        for &v in &tree.order {
            let x = ModInt61::new(dat[v]);
            match tree.parent[v] {
                None => {
                    dp1[v] = x;
                    dp2[v] = x;
                }
                Some(p) => {
                    dp1[v] = base * dp1[p] + x;
                    dp2[v] = dp2[p] + pow[tree.depth[v]] * x;
                }
            }
        }
        RollingHashOnTree {
            tree,
            base,
            dat,
            dp1,
            dp2,
            pow,
            ipow,
        }
    }

    /// a の真下から b まで、下向きに読んだハッシュ(a が `None` なら根から)。
    fn get_ud(&self, a: Option<usize>, b: usize) -> ModInt61 {
        match a {
            None => self.dp1[b],
            Some(a) => self.dp1[b] - self.dp1[a] * self.pow[self.tree.depth[b] - self.tree.depth[a]],
        }
    }

    /// a から b の真下まで、上向きに読んだハッシュ(b が `None` なら根まで)。
    fn get_du(&self, a: usize, b: Option<usize>) -> ModInt61 {
        match b {
            None => self.dp2[a],
            Some(b) => (self.dp2[a] - self.dp2[b]) * self.ipow[self.tree.depth[b] + 1],
        }
    }

    /// lid 上の閉区間 [a, b](a > b なら上り)を読んだハッシュ。
    fn from_hld_pair(&self, a: usize, b: usize) -> ModInt61 {
        let t = self.tree;
        if a <= b {
            self.get_ud(t.parent[t.order[a]], t.order[b])
        } else {
            self.get_du(t.order[a], t.parent[t.order[b]])
        }
    }

    /// パス a → b を読んだ文字列のハッシュ(先頭の文字が最上位)。
    pub fn get(&self, a: usize, b: usize) -> ModInt61 {
        let t = self.tree;
        let c = t.lca(a, b);
        let mut x1 = self.get_du(a, Some(c));
        let x2 = self.get_ud(Some(c), b);
        if !EDGE {
            x1 = x1 * self.base + ModInt61::new(self.dat[c]);
        }
        x1 * self.pow[t.depth[b] - t.depth[c]] + x2
    }

    /// パス s1 → t1 と s2 → t2 の文字列の、最長共通接頭辞の長さ。
    pub fn lcp(&self, s1: usize, t1: usize, s2: usize, t2: usize) -> usize {
        self.lcp_and_comp(s1, t1, s2, t2).0
    }

    /// 辞書順の比較。
    pub fn comp(&self, s1: usize, t1: usize, s2: usize, t2: usize) -> std::cmp::Ordering {
        self.lcp_and_comp(s1, t1, s2, t2).1
    }

    pub fn lcp_and_comp(&self, s1: usize, t1: usize, s2: usize, t2: usize) -> (usize, std::cmp::Ordering) {
        use std::cmp::Ordering::{Equal, Greater, Less};
        let t = self.tree;
        let mut lcp = 0;
        let mut path1 = t.path_decomposition(s1, t1, EDGE);
        let mut path2 = t.path_decomposition(s2, t2, EDGE);
        path1.reverse();
        path2.reverse();
        // 区間の先頭から k 個進んだ位置
        let step = |a: usize, b: usize, k: usize| if a <= b { a + k } else { a - k };
        while let (Some(&(a, b)), Some(&(c, d))) = (path1.last(), path2.last()) {
            path1.pop();
            path2.pop();
            let (n1, n2) = (a.abs_diff(b) + 1, c.abs_diff(d) + 1);
            let n = n1.min(n2);
            let (mut b, mut d) = (b, d);
            if n < n1 {
                path1.push((step(a, b, n), b));
                b = step(a, b, n - 1);
            }
            if n < n2 {
                path2.push((step(c, d, n), d));
                d = step(c, d, n - 1);
            }
            if self.from_hld_pair(a, b) == self.from_hld_pair(c, d) {
                lcp += n;
                continue;
            }
            // 先頭 k 文字が一致する最大の k
            let (mut ok, mut ng) = (0, n);
            while ng - ok > 1 {
                let k = (ok + ng) / 2;
                if self.from_hld_pair(a, step(a, b, k - 1)) == self.from_hld_pair(c, step(c, d, k - 1)) {
                    ok = k;
                } else {
                    ng = k;
                }
            }
            lcp += ok;
            let (x, y) = (self.dat[t.order[step(a, b, ok)]], self.dat[t.order[step(c, d, ok)]]);
            return (lcp, x.cmp(&y));
        }
        if !path1.is_empty() {
            return (lcp, Greater);
        }
        if !path2.is_empty() {
            return (lcp, Less);
        }
        (lcp, Equal)
    }
}
// endregion

// region: TreeWaveletMatrix requires=Tree,CompressedWaveletMatrix
/// 木の頂点(`EDGE = true` なら辺)に値とデータを載せ、パス・部分木について
/// 「値が範囲内の個数・データの積」「k 番目に小さい値」「値の小さい順に取ったときの条件つき二分探索」を答える。
/// HLD の順に並べた wavelet 行列で、パスは O(log N) 個の区間をまとめて扱う。
pub struct TreeWaveletMatrix<'a, T, Y, M: Monoid, const EDGE: bool> {
    tree: &'a Tree<T>,
    wm: CompressedWaveletMatrix<Y, M>,
}

impl<'a, T, Y, M, const EDGE: bool> TreeWaveletMatrix<'a, T, Y, M, EDGE>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    Y: Ord + Copy,
    M: Monoid,
{
    /// `a[i]` / `s[i]` は頂点 i(`EDGE` なら辺 id i)の値とデータ。辺の場合、根の位置には `root_value` を置く
    /// (どのクエリにも数えられない)。
    pub fn new(tree: &'a Tree<T>, a: &[Y], s: &[M::S], root_value: Y) -> Self {
        let n = tree.n;
        assert!(a.len() == s.len() && a.len() == if EDGE { n.saturating_sub(1) } else { n });
        let (mut a1, mut s1) = (vec![root_value; n], vec![M::identity(); n]);
        for i in 0..a.len() {
            let v = if EDGE { tree.e_to_v[i] } else { i };
            a1[tree.lid[v]] = a[i];
            s1[tree.lid[v]] = s[i].clone();
        }
        TreeWaveletMatrix {
            tree,
            wm: CompressedWaveletMatrix::with_data(&a1, &s1),
        }
    }

    /// パス s - t を、lid の上の半開区間の列にする。
    fn segments(&self, s: usize, t: usize) -> Vec<(usize, usize)> {
        self.tree
            .path_decomposition(s, t, EDGE)
            .into_iter()
            .map(|(a, b)| (a.min(b), a.max(b) + 1))
            .collect()
    }

    fn subtree_range(&self, u: usize) -> (usize, usize) {
        (self.tree.lid[u] + EDGE as usize, self.tree.rid[u])
    }

    /// パス上で値が [y1, y2) の要素の個数。
    pub fn count_path(&self, s: usize, t: usize, y1: Y, y2: Y) -> usize {
        self.segments(s, t)
            .iter()
            .map(|&(l, r)| self.wm.count(l, r, y1, y2))
            .sum()
    }

    pub fn count_subtree(&self, u: usize, y1: Y, y2: Y) -> usize {
        let (l, r) = self.subtree_range(u);
        self.wm.count(l, r, y1, y2)
    }

    /// パス上で値が [y1, y2) の要素のデータの積。
    pub fn prod_path(&self, s: usize, t: usize, y1: Y, y2: Y) -> M::S {
        self.segments(s, t).iter().fold(M::identity(), |acc, &(l, r)| {
            M::binary_operation(&acc, &self.wm.prod(l, r, y1, y2))
        })
    }

    pub fn prod_subtree(&self, u: usize, y1: Y, y2: Y) -> M::S {
        let (l, r) = self.subtree_range(u);
        self.wm.prod(l, r, y1, y2)
    }

    /// パス上の全要素のデータの積。
    pub fn prod_all_path(&self, s: usize, t: usize) -> M::S {
        self.segments(s, t).iter().fold(M::identity(), |acc, &(l, r)| {
            M::binary_operation(&acc, &self.wm.prod_all(l, r))
        })
    }

    pub fn prod_all_subtree(&self, u: usize) -> M::S {
        let (l, r) = self.subtree_range(u);
        self.wm.prod_all(l, r)
    }

    /// パス上で k 番目(0 始まり)に小さい値。k が要素数以上なら `None`。
    pub fn kth_path(&self, s: usize, t: usize, k: usize) -> Option<Y> {
        self.wm.max_right_many(|_, cnt, _| cnt <= k, &self.segments(s, t)).0
    }

    pub fn kth_subtree(&self, u: usize, k: usize) -> Option<Y> {
        let (l, r) = self.subtree_range(u);
        self.wm.max_right_many(|_, cnt, _| cnt <= k, &[(l, r)]).0
    }

    /// パス上の中央値。要素数が偶数のとき、`upper` なら大きいほう。
    pub fn median_path(&self, upper: bool, s: usize, t: usize) -> Option<Y> {
        let segs = self.segments(s, t);
        let n: usize = segs.iter().map(|&(l, r)| r - l).sum();
        if n == 0 {
            return None;
        }
        let k = if upper { n / 2 } else { (n - 1) / 2 };
        self.wm.max_right_many(|_, cnt, _| cnt <= k, &segs).0
    }

    pub fn median_subtree(&self, upper: bool, u: usize) -> Option<Y> {
        let (l, r) = self.subtree_range(u);
        if l == r {
            return None;
        }
        let k = if upper { (r - l) / 2 } else { (r - l - 1) / 2 };
        self.wm.max_right_many(|_, cnt, _| cnt <= k, &[(l, r)]).0
    }

    /// パス上の要素を値の小さい順に見て、「値が y 未満の要素の (個数, 積)」について `check(y, 個数, 積)` が
    /// true である最大の y と、そのときの個数・積。y は「全部」のとき `None`。
    pub fn max_right_path(
        &self,
        check: impl Fn(Option<Y>, usize, &M::S) -> bool,
        s: usize,
        t: usize,
    ) -> (Option<Y>, usize, M::S) {
        self.wm.max_right_many(check, &self.segments(s, t))
    }

    pub fn max_right_subtree(
        &self,
        check: impl Fn(Option<Y>, usize, &M::S) -> bool,
        u: usize,
    ) -> (Option<Y>, usize, M::S) {
        let (l, r) = self.subtree_range(u);
        self.wm.max_right_many(check, &[(l, r)])
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_tree(n: usize) -> Graph<i64, false> {
        let mut g = Graph::new(n);
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            perm.swap(i, rng(i as u64 + 1) as usize);
        }
        for v in 1..n {
            let p = if rng(3) == 0 { v - 1 } else { rng(v as u64) as usize };
            g.add(perm[p], perm[v], 1);
        }
        g.build();
        g
    }

    fn rand_graph(n: usize, m: usize) -> Graph<i64, false> {
        let mut g = Graph::new(n);
        for _ in 0..m {
            g.add(rng(n as u64) as usize, rng(n as u64) as usize, 1);
        }
        g.build();
        g
    }

    /// 辺 skip_e と頂点 skip_v を除いたときの成分番号(除いた頂点は usize::MAX)
    fn comps(g: &Graph<i64, false>, skip_e: usize, skip_v: usize) -> Vec<usize> {
        let n = g.n();
        let mut c = vec![usize::MAX; n];
        let mut k = 0;
        for s in 0..n {
            if c[s] != usize::MAX || s == skip_v {
                continue;
            }
            c[s] = k;
            let mut st = vec![s];
            while let Some(v) = st.pop() {
                for e in &g[v] {
                    if e.id != skip_e && e.to != skip_v && c[e.to] == usize::MAX {
                        c[e.to] = k;
                        st.push(e.to);
                    }
                }
            }
            k += 1;
        }
        c
    }

    #[test]
    fn grid_decremental_matches_naive() {
        for _ in 0..200 {
            let (h, w) = (1 + rng(6) as usize, 1 + rng(6) as usize);
            let mut gd = GridDecrementalConnectivity::new(h, w);
            // 通れる辺の一覧
            let mut es = vec![];
            for x in 0..h {
                for y in 0..w {
                    if x + 1 < h {
                        es.push((x, y, x + 1, y));
                    }
                    if y + 1 < w {
                        es.push((x, y, x, y + 1));
                    }
                }
            }
            for i in (1..es.len()).rev() {
                es.swap(i, rng(i as u64 + 1) as usize);
            }
            let mut alive = vec![true; es.len()];
            for i in 0..es.len() {
                let (x1, y1, x2, y2) = es[i];
                if gd.get(x1, y1) == gd.get(x2, y2) {
                    alive[i] = false;
                    if rng(2) == 0 {
                        gd.cut(x1, y1, x2, y2);
                    } else {
                        gd.cut(x2, y2, x1, y1);
                    }
                }
                let mut uf = Dsu::new(h * w);
                for j in 0..es.len() {
                    let (a, b, c, d) = es[j];
                    assert_eq!(gd.can_go(a, b, c, d), alive[j]);
                    // 別の成分どうしの辺は、切っていなくてもつながらない(切るのは同じ成分の辺だけ)
                    if alive[j] && gd.get(a, b) == gd.get(c, d) {
                        uf.merge(a * w + b, c * w + d);
                    }
                }
                // 生きている辺は全部同じ成分の中にあるはず(別成分をまたぐ辺は i 以前に見た未切断のものだけ)
                for a in 0..h * w {
                    for b in 0..h * w {
                        let same = gd.get(a / w, a % w) == gd.get(b / w, b % w);
                        assert_eq!(uf.same(a, b), same);
                    }
                }
                assert_eq!(gd.n_comp, uf.groups().len());
                for grp in uf.groups() {
                    assert_eq!(gd.sz[gd.get(grp[0] / w, grp[0] % w)], grp.len());
                }
            }
        }
    }

    #[test]
    fn incremental_bridge_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(10) as usize;
            let mut ib = IncrementalBridgeConnectivity::new(n);
            let mut g_edges: Vec<(usize, usize)> = vec![];
            for _ in 0..rng(20) {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                ib.add_edge(a, b);
                g_edges.push((a, b));
                let mut g: Graph<i64, false> = Graph::new(n);
                for &(a, b) in &g_edges {
                    g.add(a, b, 1);
                }
                g.build();
                let base = comps(&g, usize::MAX, usize::MAX);
                let nc = base.iter().max().unwrap() + 1;
                let mut bridges = 0;
                let mut two = vec![vec![true; n]; n];
                for u in 0..n {
                    for v in 0..n {
                        two[u][v] = base[u] == base[v];
                    }
                }
                for e in 0..g_edges.len() {
                    let c = comps(&g, e, usize::MAX);
                    if c.iter().max().unwrap() + 1 > nc {
                        bridges += 1;
                    }
                    for u in 0..n {
                        for v in 0..n {
                            two[u][v] &= c[u] == c[v];
                        }
                    }
                }
                assert_eq!(ib.count_bridges(), bridges);
                assert_eq!(ib.count_components(), nc);
                for u in 0..n {
                    for v in 0..n {
                        assert_eq!(ib.connected(u, v), base[u] == base[v]);
                        assert_eq!(ib.two_edge_connected(u, v), two[u][v]);
                    }
                    assert_eq!(ib.two_edge_size(u), (0..n).filter(|&v| two[u][v]).count());
                }
            }
        }
    }

    #[test]
    fn incremental_centroid_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(20) as usize;
            let g = rand_tree(n);
            // IncrementalCentroid は最初の重心を頂点 0 に置くので、根はどこでもよい
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let mut ic = IncrementalCentroid::new(&tree);
            let mut w = vec![0i64; n];
            for _ in 0..40 {
                let v = if rng(4) == 0 {
                    rng(n as u64) as usize
                } else {
                    rng((n as u64).min(3)) as usize * (n / 3).max(1) % n
                };
                w[v] += 1;
                ic.add(v);
                let total: i64 = w.iter().sum();
                assert_eq!(ic.wt_sum, total);
                // 重心から各方向の重み
                let c = ic.cent;
                let mut mx = 0;
                for e in &g[c] {
                    let side: i64 = (0..n)
                        .filter(|&u| u != c && tree.jump(c, u, 1) == Some(e.to))
                        .map(|u| w[u])
                        .sum();
                    assert!(2 * side <= total, "重心の条件");
                    mx = mx.max(side);
                    if e.to == ic.max_subtree.0 && ic.max_subtree.1 > 0 {
                        assert_eq!(side, ic.max_subtree.1);
                    }
                }
                assert_eq!(ic.max_subtree.1, mx);
            }
        }
    }

    #[test]
    fn mo_on_tree_matches_naive() {
        for _ in 0..200 {
            let n = 1 + rng(15) as usize;
            let g = rand_tree(n);
            let tree = Tree::new(&g, rng(n as u64) as usize);
            for oriented in [false, true] {
                let qs: Vec<(usize, usize)> = (0..rng(20))
                    .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                    .collect();
                let check = |q: usize, path: &VecDeque<usize>| {
                    let want = tree.restore_path(qs[q].0, qs[q].1);
                    let got: Vec<usize> = path.iter().copied().collect();
                    let rev: Vec<usize> = got.iter().rev().copied().collect();
                    assert!(got == want || (!oriented && rev == want));
                };
                let mut path: VecDeque<usize> = VecDeque::new();
                let mut seen = 0;
                let mut vertex = |op: MoTreeOp| match op {
                    MoTreeOp::Init(r) => path.push_back(r),
                    MoTreeOp::AddLeft(v) => path.push_front(v),
                    MoTreeOp::AddRight(v) => path.push_back(v),
                    MoTreeOp::RemoveLeft(v) => assert_eq!(path.pop_front(), Some(v)),
                    MoTreeOp::RemoveRight(v) => assert_eq!(path.pop_back(), Some(v)),
                    MoTreeOp::Query(q) => {
                        seen += 1;
                        check(q, &path)
                    }
                };
                // 辺の版: 辺 (frm, to) の列からパスを組み立てる
                let mut epath: VecDeque<(usize, usize)> = VecDeque::new();
                let mut eseen = 0;
                let mut edge = |op: MoTreeEdgeOp| match op {
                    MoTreeEdgeOp::Init(_) => {}
                    MoTreeEdgeOp::AddLeft(a, b) => epath.push_front((a, b)),
                    MoTreeEdgeOp::AddRight(a, b) => epath.push_back((a, b)),
                    MoTreeEdgeOp::RemoveLeft(a, b) => assert_eq!(epath.pop_front(), Some((a, b))),
                    MoTreeEdgeOp::RemoveRight(a, b) => assert_eq!(epath.pop_back(), Some((a, b))),
                    MoTreeEdgeOp::Query(q) => {
                        eseen += 1;
                        let want = tree.restore_path(qs[q].0, qs[q].1);
                        let got: Vec<(usize, usize)> = epath.iter().copied().collect();
                        let fwd: Vec<(usize, usize)> = want.windows(2).map(|w| (w[0], w[1])).collect();
                        let bwd: Vec<(usize, usize)> = want.windows(2).rev().map(|w| (w[1], w[0])).collect();
                        assert!(got == fwd || (!oriented && got == bwd));
                    }
                };
                if oriented {
                    let mut mo = MoOnTree::<i64, true>::new(&tree);
                    qs.iter().for_each(|&(u, v)| mo.add(u, v));
                    mo.calc_vertex(&mut vertex);
                    mo.calc_edge(&mut edge);
                } else {
                    let mut mo = MoOnTree::<i64, false>::new(&tree);
                    qs.iter().for_each(|&(u, v)| mo.add(u, v));
                    mo.calc_vertex(&mut vertex);
                    mo.calc_edge(&mut edge);
                }
                assert_eq!((seen, eseen), (qs.len(), qs.len()));
            }
        }
    }

    #[test]
    fn range_edge_component_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(8) as usize;
            let g = rand_graph(n, rng(15) as usize);
            let m = g.m();
            let mut rq = RangeEdgeConnectedComponentQuery::new(&g);
            let mut qs = vec![];
            for _ in 0..20 {
                let (a, b) = (rng(m as u64 + 1) as usize, rng(m as u64 + 1) as usize);
                qs.push((a.min(b), a.max(b)));
                rq.add_query(a.min(b), a.max(b));
            }
            let want: Vec<usize> = qs
                .iter()
                .map(|&(l, r)| {
                    let mut uf = Dsu::new(n);
                    for e in &g.edges()[l..r] {
                        uf.merge(e.frm, e.to);
                    }
                    uf.groups().len()
                })
                .collect();
            assert_eq!(rq.calc(), want);
        }
    }

    #[test]
    fn remove_one_matches_naive() {
        for _ in 0..500 {
            let n = 1 + rng(9) as usize;
            let g = rand_graph(n, rng(14) as usize);
            let re = RemoveOneEdgeConnectivity::new(&g);
            for e in 0..g.m() {
                let c = comps(&g, e, usize::MAX);
                assert_eq!(re.n_comp(e), c.iter().max().unwrap() + 1);
                for u in 0..n {
                    assert_eq!(re.size(e, u), c.iter().filter(|&&x| x == c[u]).count());
                    for v in 0..n {
                        assert_eq!(re.is_connected(e, u, v), c[u] == c[v]);
                    }
                }
            }
            let rv = RemoveOneVertexConnectivity::new(&g);
            for rm in 0..n {
                let c = comps(&g, usize::MAX, rm);
                let nc = c.iter().filter(|&&x| x != usize::MAX).max().map_or(0, |x| x + 1);
                assert_eq!(rv.n_comp(rm), nc);
                for u in 0..n {
                    if u == rm {
                        continue;
                    }
                    assert_eq!(rv.size(rm, u), c.iter().filter(|&&x| x == c[u]).count());
                    for v in 0..n {
                        if v != rm {
                            assert_eq!(rv.is_connected(rm, u, v), c[u] == c[v]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rolling_hash_on_tree_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(15) as usize;
            let g = rand_tree(n);
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let cv: Vec<u64> = (0..n).map(|_| 1 + rng(2)).collect();
            let ce: Vec<u64> = (0..n.saturating_sub(1)).map(|_| 1 + rng(2)).collect();
            let rv = RollingHashOnTree::<i64, false>::new(&tree, |v| cv[v], None);
            let re = RollingHashOnTree::<i64, true>::new(&tree, |e| ce[e], None);
            let str_v = |a: usize, b: usize| -> Vec<u64> { tree.restore_path(a, b).iter().map(|&v| cv[v]).collect() };
            let str_e = |a: usize, b: usize| -> Vec<u64> {
                tree.restore_path(a, b)
                    .windows(2)
                    .map(|w| {
                        if tree.parent[w[0]] == Some(w[1]) {
                            ce[tree.v_to_e[w[0]].unwrap()]
                        } else {
                            ce[tree.v_to_e[w[1]].unwrap()]
                        }
                    })
                    .collect()
            };
            let hash = |s: &[u64], base: ModInt61| s.iter().fold(ModInt61::new(0), |h, &c| h * base + ModInt61::new(c));
            for _ in 0..40 {
                let r = |_: ()| rng(n as u64) as usize;
                let (a, b, c, d) = (r(()), r(()), r(()), r(()));
                for (s1, s2, got, h1) in [
                    (
                        str_v(a, b),
                        str_v(c, d),
                        rv.lcp_and_comp(a, b, c, d),
                        rv.get(a, b) == hash(&str_v(a, b), rv.base),
                    ),
                    (
                        str_e(a, b),
                        str_e(c, d),
                        re.lcp_and_comp(a, b, c, d),
                        re.get(a, b) == hash(&str_e(a, b), re.base),
                    ),
                ] {
                    assert!(h1);
                    let l = s1.iter().zip(&s2).take_while(|(x, y)| x == y).count();
                    assert_eq!(got, (l, s1.cmp(&s2)));
                }
            }
        }
    }

    #[test]
    fn tree_wavelet_matrix_matches_naive() {
        for _ in 0..300 {
            let n = 1 + rng(15) as usize;
            let g = rand_tree(n);
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let av: Vec<i64> = (0..n).map(|_| rng(10) as i64 - 5).collect();
            let sv: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let ae: Vec<i64> = (0..n - 1).map(|_| rng(10) as i64 - 5).collect();
            let se: Vec<i64> = (0..n - 1).map(|_| rng(10) as i64).collect();
            let tv = TreeWaveletMatrix::<i64, i64, Additive<i64>, false>::new(&tree, &av, &sv, 0);
            let te = TreeWaveletMatrix::<i64, i64, Additive<i64>, true>::new(&tree, &ae, &se, 0);
            for _ in 0..30 {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let (y1, y2) = (rng(12) as i64 - 6, rng(12) as i64 - 6);
                let (y1, y2) = (y1.min(y2), y1.max(y2));
                let path = tree.restore_path(a, b);
                let pv: Vec<(i64, i64)> = path.iter().map(|&v| (av[v], sv[v])).collect();
                let pe: Vec<(i64, i64)> = path
                    .windows(2)
                    .map(|w| {
                        let e = if tree.parent[w[0]] == Some(w[1]) {
                            tree.v_to_e[w[0]].unwrap()
                        } else {
                            tree.v_to_e[w[1]].unwrap()
                        };
                        (ae[e], se[e])
                    })
                    .collect();
                let sub_v: Vec<(i64, i64)> = (0..n)
                    .filter(|&u| tree.in_subtree(u, a))
                    .map(|u| (av[u], sv[u]))
                    .collect();
                let sub_e: Vec<(i64, i64)> = (0..n)
                    .filter(|&u| u != a && tree.in_subtree(u, a))
                    .map(|u| (ae[tree.v_to_e[u].unwrap()], se[tree.v_to_e[u].unwrap()]))
                    .collect();
                let k = rng(n as u64 + 1) as usize;
                let lim = rng(40) as i64;
                let check = |items: &[(i64, i64)],
                             cnt: usize,
                             prod: i64,
                             all: i64,
                             kth: Option<i64>,
                             med: [Option<i64>; 2],
                             mr: (Option<i64>, usize, i64)| {
                    let mut sorted = items.to_vec();
                    sorted.sort();
                    assert_eq!(cnt, items.iter().filter(|x| y1 <= x.0 && x.0 < y2).count());
                    assert_eq!(
                        prod,
                        items.iter().filter(|x| y1 <= x.0 && x.0 < y2).map(|x| x.1).sum::<i64>()
                    );
                    assert_eq!(all, items.iter().map(|x| x.1).sum::<i64>());
                    assert_eq!(kth, sorted.get(k).map(|x| x.0));
                    let m = sorted.len();
                    assert_eq!(med[0], if m == 0 { None } else { Some(sorted[(m - 1) / 2].0) });
                    assert_eq!(med[1], if m == 0 { None } else { Some(sorted[m / 2].0) });
                    // 値が y 未満のデータの和が lim 以下である最大の y
                    let below = |y: i64| items.iter().filter(|x| x.0 < y).map(|x| x.1).sum::<i64>();
                    let yy = mr.0.unwrap_or(100);
                    assert_eq!((mr.1, mr.2), (items.iter().filter(|x| x.0 < yy).count(), below(yy)));
                    assert!(mr.2 <= lim);
                    if mr.0.is_some() {
                        assert!(below(yy + 1) > lim);
                    }
                };
                check(
                    &pv,
                    tv.count_path(a, b, y1, y2),
                    tv.prod_path(a, b, y1, y2),
                    tv.prod_all_path(a, b),
                    tv.kth_path(a, b, k),
                    [tv.median_path(false, a, b), tv.median_path(true, a, b)],
                    tv.max_right_path(|_, _, s| *s <= lim, a, b),
                );
                check(
                    &pe,
                    te.count_path(a, b, y1, y2),
                    te.prod_path(a, b, y1, y2),
                    te.prod_all_path(a, b),
                    te.kth_path(a, b, k),
                    [te.median_path(false, a, b), te.median_path(true, a, b)],
                    te.max_right_path(|_, _, s| *s <= lim, a, b),
                );
                check(
                    &sub_v,
                    tv.count_subtree(a, y1, y2),
                    tv.prod_subtree(a, y1, y2),
                    tv.prod_all_subtree(a),
                    tv.kth_subtree(a, k),
                    [tv.median_subtree(false, a), tv.median_subtree(true, a)],
                    tv.max_right_subtree(|_, _, s| *s <= lim, a),
                );
                check(
                    &sub_e,
                    te.count_subtree(a, y1, y2),
                    te.prod_subtree(a, y1, y2),
                    te.prod_all_subtree(a),
                    te.kth_subtree(a, k),
                    [te.median_subtree(false, a), te.median_subtree(true, a)],
                    te.max_right_subtree(|_, _, s| *s <= lim, a),
                );
            }
        }
    }
}
