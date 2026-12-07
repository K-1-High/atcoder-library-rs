//! 移植元: https://maspypy.github.io/library/graph/ds/link_cut_tree.hpp
//!         https://maspypy.github.io/library/graph/ds/lct_node_base.hpp
//!         https://maspypy.github.io/library/graph/ds/lct_node_monoid.hpp
//!         https://maspypy.github.io/library/graph/ds/lct_node_commutative_monoid.hpp

use crate::alg::group::Group;
use ac_library::Monoid;

// region: LinkCutTree requires=Group
const LCT_NIL: u32 = u32::MAX;

struct LctNode<S> {
    l: u32,
    r: u32,
    p: u32,
    /// 重いパス(splay 木)の中での部分木の頂点数
    size: u32,
    rev: bool,
    /// 頂点の値、splay 木の部分木の積(パスの上から下へ)、その逆向きの積
    vx: S,
    x: S,
    rx: S,
    /// 軽い辺でぶら下がる部分木の値の積(部分木クエリ用)
    mid: S,
}

/// 辺の追加・削除ができる森で、パスの積・LCA・距離・根の付け替えを償却 O(log n) で行う。
/// 各「重いパス」を、根側が左・葉側が右になる splay 木で持つ。
///
/// 頂点に `ac_library::Monoid` の値を載せる(非可換でよい。値が要らなければ `Additive<i64>` などで 0 のまま使う)。
/// `new_subtree` で作ると、可換群の値について部分木の積 `prod_subtree` が引ける。
/// その場合、各頂点は軽い辺の先の部分木の値も抱えるので、`prod_path` / `max_path` は使えない(パスの積にならない)。
type InverseFn<S> = fn(&S) -> S;

pub struct LinkCutTree<M: Monoid> {
    nodes: Vec<LctNode<M::S>>,
    /// 部分木クエリを使うときだけ入る(逆元の関数)
    inverse: Option<InverseFn<M::S>>,
}

impl<M: Group> LinkCutTree<M> {
    /// 部分木の積も引ける版。値は可換群であること。
    pub fn new_subtree(n: usize) -> Self {
        let mut t = Self::new(n);
        t.inverse = Some(M::inverse);
        t
    }

    /// 木を root で根付けたときの、v の部分木の値の積。根を変える。
    pub fn prod_subtree(&mut self, v: usize, root: usize) -> M::S {
        assert!(self.inverse.is_some(), "new_subtree で作ること");
        if v == root {
            self.evert(root);
            return self.nodes[root].x.clone();
        }
        // v の親側の辺を一度切ると、v を含む木がそのまま部分木になる
        let p = self.jump(v, root, 1);
        self.cut(v, p);
        let res = self.nodes[v].x.clone();
        self.link(v, p);
        res
    }
}

impl<M: Monoid> LinkCutTree<M> {
    /// 辺のない n 頂点。値はすべて単位元。
    pub fn new(n: usize) -> Self {
        let nodes = (0..n)
            .map(|_| LctNode {
                l: LCT_NIL,
                r: LCT_NIL,
                p: LCT_NIL,
                size: 1,
                rev: false,
                vx: M::identity(),
                x: M::identity(),
                rx: M::identity(),
                mid: M::identity(),
            })
            .collect();
        Self { nodes, inverse: None }
    }

    fn update(&mut self, c: u32) {
        let (l, r) = (self.nodes[c as usize].l, self.nodes[c as usize].r);
        let mut size = 1;
        let mut x = self.nodes[c as usize].vx.clone();
        if self.inverse.is_some() {
            x = M::binary_operation(&x, &self.nodes[c as usize].mid);
        }
        let mut rx = x.clone();
        if l != LCT_NIL {
            size += self.nodes[l as usize].size;
            x = M::binary_operation(&self.nodes[l as usize].x, &x);
            rx = M::binary_operation(&rx, &self.nodes[l as usize].rx);
        }
        if r != LCT_NIL {
            size += self.nodes[r as usize].size;
            x = M::binary_operation(&x, &self.nodes[r as usize].x);
            rx = M::binary_operation(&self.nodes[r as usize].rx, &rx);
        }
        let n = &mut self.nodes[c as usize];
        (n.size, n.x, n.rx) = (size, x, rx);
    }

    fn reverse_node(&mut self, c: u32) {
        let n = &mut self.nodes[c as usize];
        n.rev ^= true;
        std::mem::swap(&mut n.l, &mut n.r);
        std::mem::swap(&mut n.x, &mut n.rx);
    }

    fn push(&mut self, c: u32) {
        if self.nodes[c as usize].rev {
            let (l, r) = (self.nodes[c as usize].l, self.nodes[c as usize].r);
            if l != LCT_NIL {
                self.reverse_node(l);
            }
            if r != LCT_NIL {
                self.reverse_node(r);
            }
            self.nodes[c as usize].rev = false;
        }
    }

    /// 親との関係: 0 = splay 木の根(親がないか、軽い辺でつながる)、1 = 左の子、-1 = 右の子
    #[inline]
    fn state(&self, n: u32) -> i8 {
        let p = self.nodes[n as usize].p;
        if p == LCT_NIL {
            0
        } else if self.nodes[p as usize].l == n {
            1
        } else if self.nodes[p as usize].r == n {
            -1
        } else {
            0
        }
    }

    fn rotate(&mut self, n: u32) {
        let p = self.nodes[n as usize].p;
        let pp = self.nodes[p as usize].p;
        let c;
        if self.nodes[p as usize].l == n {
            c = self.nodes[n as usize].r;
            self.nodes[n as usize].r = p;
            self.nodes[p as usize].l = c;
        } else {
            c = self.nodes[n as usize].l;
            self.nodes[n as usize].l = p;
            self.nodes[p as usize].r = c;
        }
        // 子の付け替えが済んだ p を先に、次に n を更新する(c の親は積に関係しない)
        if c != LCT_NIL {
            self.nodes[c as usize].p = p;
        }
        self.update(p);
        self.update(n);
        if pp != LCT_NIL {
            if self.nodes[pp as usize].l == p {
                self.nodes[pp as usize].l = n;
            } else if self.nodes[pp as usize].r == p {
                self.nodes[pp as usize].r = n;
            }
            // どちらでもなければ軽い辺。pp の mid に入っている値は p の部分木全体の積で、n に替わっても同じ
        }
        self.nodes[n as usize].p = pp;
        self.nodes[p as usize].p = n;
    }

    fn splay(&mut self, c: u32) {
        self.push(c);
        while self.state(c) != 0 {
            let p = self.nodes[c as usize].p;
            if self.state(p) == 0 {
                self.push(p);
                self.push(c);
                self.rotate(c);
            } else {
                let pp = self.nodes[p as usize].p;
                self.push(pp);
                self.push(p);
                self.push(c);
                if self.state(c) == self.state(p) {
                    self.rotate(p);
                    self.rotate(c);
                } else {
                    self.rotate(c);
                    self.rotate(c);
                }
            }
        }
    }

    /// 根から c までを1本の重いパスにし、c をその splay 木の根にする。
    /// 返り値は、最後に乗り換えたパスの入口(c と直前に expose した頂点の LCA に当たる)。
    fn expose_node(&mut self, c: u32) -> u32 {
        let (mut now, mut rp) = (c, LCT_NIL);
        while now != LCT_NIL {
            self.splay(now);
            // 今の重い子を軽い辺に落とし、下から来たパスを重い子にする
            if self.inverse.is_some() {
                let r = self.nodes[now as usize].r;
                if r != LCT_NIL {
                    let m = M::binary_operation(&self.nodes[now as usize].mid, &self.nodes[r as usize].x);
                    self.nodes[now as usize].mid = m;
                }
                if rp != LCT_NIL {
                    let inv = (self.inverse.unwrap())(&self.nodes[rp as usize].x);
                    let m = M::binary_operation(&self.nodes[now as usize].mid, &inv);
                    self.nodes[now as usize].mid = m;
                }
            }
            self.nodes[now as usize].r = rp;
            self.update(now);
            rp = now;
            now = self.nodes[now as usize].p;
        }
        self.splay(c);
        rp
    }

    /// 根から c までを1本の重いパスにする。返り値は上の `expose_node` と同じ(通常は使わない)。
    pub fn expose(&mut self, c: usize) -> Option<usize> {
        let x = self.expose_node(c as u32);
        (x != LCT_NIL).then_some(x as usize)
    }

    /// c を、それが属する木の根にする。
    pub fn evert(&mut self, c: usize) {
        self.expose_node(c as u32);
        self.reverse_node(c as u32);
        self.push(c as u32);
    }

    /// c が属する木の根。
    pub fn get_root(&mut self, c: usize) -> usize {
        let mut c = c as u32;
        self.expose_node(c);
        self.push(c);
        while self.nodes[c as usize].l != LCT_NIL {
            c = self.nodes[c as usize].l;
            self.push(c);
        }
        self.splay(c);
        c as usize
    }

    /// c の親が p になるように辺を張る。c と p は別の木にあること。p の側の根は変わらない。
    pub fn link(&mut self, c: usize, p: usize) {
        self.evert(c);
        self.expose_node(p as u32);
        self.push(p as u32);
        assert!(self.nodes[c].p == LCT_NIL && self.nodes[p].r == LCT_NIL);
        self.nodes[c].p = p as u32;
        self.nodes[p].r = c as u32;
        self.update(p as u32);
    }

    /// 辺 a-b を切る。a と b がそれぞれの木の根になる。
    pub fn cut(&mut self, a: usize, b: usize) {
        self.evert(a);
        self.expose_node(b as u32);
        assert!(
            self.nodes[b].p == LCT_NIL && self.nodes[b].l == a as u32,
            "辺 a-b がない"
        );
        self.nodes[a].p = LCT_NIL;
        self.nodes[b].l = LCT_NIL;
        self.update(b as u32);
    }

    /// 今の根についての LCA。u と v は同じ木にあること。根は変えない。
    pub fn lca(&mut self, u: usize, v: usize) -> usize {
        assert_eq!(self.get_root(u), self.get_root(v));
        self.expose_node(u as u32);
        self.expose_node(v as u32) as usize
    }

    /// u-v の間の辺の数。根を変える。
    pub fn dist(&mut self, u: usize, v: usize) -> usize {
        self.evert(u);
        self.expose_node(v as u32);
        self.nodes[v].size as usize - 1
    }

    /// 今の根からの深さ。根は変えない。
    pub fn depth(&mut self, v: usize) -> usize {
        self.expose_node(v as u32);
        self.nodes[v].size as usize - 1
    }

    /// u から v へ k 歩進んだ頂点(k は u-v の距離以下)。根を変える。
    pub fn jump(&mut self, u: usize, v: usize, mut k: usize) -> usize {
        self.evert(v);
        self.expose_node(u as u32);
        assert!(k < self.nodes[u].size as usize);
        let mut c = u as u32;
        loop {
            self.push(c);
            let r = self.nodes[c as usize].r;
            let rs = if r == LCT_NIL {
                0
            } else {
                self.nodes[r as usize].size as usize
            };
            if k < rs {
                c = r;
            } else if k == rs {
                break;
            } else {
                k -= rs + 1;
                c = self.nodes[c as usize].l;
            }
        }
        self.splay(c);
        c as usize
    }

    /// 今の根についての親。根なら `None`。根は変えない。
    pub fn get_parent(&mut self, x: usize) -> Option<usize> {
        let mut c = x as u32;
        self.expose_node(c);
        self.push(c);
        if self.nodes[c as usize].l == LCT_NIL {
            return None;
        }
        c = self.nodes[c as usize].l;
        self.push(c);
        while self.nodes[c as usize].r != LCT_NIL {
            c = self.nodes[c as usize].r;
            self.push(c);
        }
        Some(c as usize)
    }

    /// 頂点 c の値を x にする。根を変える。
    pub fn set(&mut self, c: usize, x: M::S) {
        self.evert(c);
        self.nodes[c].vx = x;
        self.update(c as u32);
    }

    pub fn get(&self, c: usize) -> M::S {
        self.nodes[c].vx.clone()
    }

    /// a から b へのパス上の値を、a から順に掛けた積。根を変える。
    pub fn prod_path(&mut self, a: usize, b: usize) -> M::S {
        self.evert(a);
        self.expose_node(b as u32);
        self.nodes[b].x.clone()
    }

    /// u から v へのパスで、u からの積が `check` を満たす最後の頂点。u だけでも満たさなければ `None`。根を変える。
    pub fn max_path(&mut self, check: impl Fn(&M::S) -> bool, u: usize, v: usize) -> Option<usize> {
        self.evert(u);
        self.expose_node(v as u32);
        let mut c = v as u32;
        let (mut last_ok, mut last) = (LCT_NIL, LCT_NIL);
        let mut lprod = M::identity();
        while c != LCT_NIL {
            last = c;
            self.push(c);
            let l = self.nodes[c as usize].l;
            let mut x = lprod.clone();
            if l != LCT_NIL {
                x = M::binary_operation(&x, &self.nodes[l as usize].x);
            }
            x = M::binary_operation(&x, &self.nodes[c as usize].vx);
            if check(&x) {
                last_ok = c;
                lprod = x;
                c = self.nodes[c as usize].r;
            } else {
                c = l;
            }
        }
        self.splay(last);
        (last_ok != LCT_NIL).then_some(last_ok as usize)
    }

    /// v を含む重いパスの頂点を、根側から順に(デバッグ用)。
    pub fn collect_heavy_path(&mut self, v: usize) -> Vec<usize> {
        let mut c = v as u32;
        while self.state(c) != 0 {
            c = self.nodes[c as usize].p;
        }
        let mut res = Vec::new();
        // (頂点, 祖先の反転を合わせた向き, 自分を出力済みか)
        let mut st = vec![(c, false, false)];
        while let Some((c, rev, visited)) = st.pop() {
            let n = &self.nodes[c as usize];
            if visited {
                res.push(c as usize);
                continue;
            }
            let (first, second) = if rev { (n.r, n.l) } else { (n.l, n.r) };
            let nrev = rev ^ n.rev;
            if second != LCT_NIL {
                st.push((second, nrev, false));
            }
            st.push((c, rev, true));
            if first != LCT_NIL {
                st.push((first, nrev, false));
            }
        }
        res
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Additive;

    struct Cat;
    impl Monoid for Cat {
        type S = Vec<u8>;
        fn identity() -> Vec<u8> {
            Vec::new()
        }
        fn binary_operation(a: &Vec<u8>, b: &Vec<u8>) -> Vec<u8> {
            [a.as_slice(), b.as_slice()].concat()
        }
    }

    /// 素朴な森
    struct Naive {
        adj: Vec<Vec<usize>>,
    }
    impl Naive {
        fn path(&self, a: usize, b: usize) -> Option<Vec<usize>> {
            let n = self.adj.len();
            let mut par = vec![usize::MAX; n];
            let mut st = vec![a];
            let mut seen = vec![false; n];
            seen[a] = true;
            while let Some(v) = st.pop() {
                for &w in &self.adj[v] {
                    if !seen[w] {
                        seen[w] = true;
                        par[w] = v;
                        st.push(w);
                    }
                }
            }
            if !seen[b] {
                return None;
            }
            let mut p = vec![b];
            while *p.last().unwrap() != a {
                p.push(par[*p.last().unwrap()]);
            }
            p.reverse();
            Some(p)
        }
    }

    #[test]
    fn naive() {
        for _ in 0..200 {
            let n = 1 + rng(10) as usize;
            let mut lct = LinkCutTree::<Cat>::new(n);
            let mut sub = LinkCutTree::<Additive<i64>>::new_subtree(n);
            let mut nv = Naive {
                adj: vec![Vec::new(); n],
            };
            let mut val: Vec<u8> = (0..n).map(|i| b'a' + i as u8).collect();
            let mut w: Vec<i64> = vec![0; n];
            for v in 0..n {
                lct.set(v, vec![val[v]]);
            }
            for _ in 0..150 {
                let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let path = nv.path(a, b);
                match rng(8) {
                    0 | 1 => {
                        if path.is_none() {
                            lct.link(a, b);
                            sub.link(a, b);
                            nv.adj[a].push(b);
                            nv.adj[b].push(a);
                        }
                    }
                    2 => {
                        if nv.adj[a].contains(&b) {
                            lct.cut(a, b);
                            sub.cut(a, b);
                            nv.adj[a].retain(|&x| x != b);
                            nv.adj[b].retain(|&x| x != a);
                        }
                    }
                    3 => {
                        val[a] = b'a' + rng(26) as u8;
                        lct.set(a, vec![val[a]]);
                        w[a] = rng(100) as i64;
                        sub.set(a, w[a]);
                    }
                    4 => {
                        assert_eq!(lct.get_root(a) == lct.get_root(b), path.is_some());
                        if let Some(p) = &path {
                            assert_eq!(lct.prod_path(a, b), p.iter().map(|&v| val[v]).collect::<Vec<u8>>());
                            assert_eq!(lct.dist(a, b), p.len() - 1);
                            let k = rng(p.len() as u64) as usize;
                            assert_eq!(lct.jump(a, b, k), p[k]);
                            // a からの積の長さが k + 1 以下である最後の頂点
                            assert_eq!(lct.max_path(|s| s.len() <= k + 1, a, b), Some(p[k]));
                            assert_eq!(lct.max_path(|s| s.is_empty(), a, b), None);
                        }
                    }
                    5 => {
                        // 根を r にしたときの LCA・深さ・親
                        let r = rng(n as u64) as usize;
                        if let (Some(pa), Some(pb)) = (nv.path(r, a), nv.path(r, b)) {
                            lct.evert(r);
                            let common = pa.iter().zip(&pb).take_while(|(x, y)| x == y).count();
                            assert_eq!(lct.lca(a, b), pa[common - 1]);
                            assert_eq!(lct.depth(a), pa.len() - 1);
                            assert_eq!(lct.get_parent(a), pa.len().checked_sub(2).map(|i| pa[i]));
                            assert_eq!(lct.get_root(a), r);
                        }
                    }
                    6 => {
                        if let Some(p) = &path {
                            // 根を b にしたときの a の部分木 = b から a を通らないと行けない頂点と a 自身
                            let comp: Vec<usize> = (0..n)
                                .filter(|&v| nv.path(b, v).map_or(false, |q| q.contains(&a)))
                                .collect();
                            assert_eq!(
                                sub.prod_subtree(a, b),
                                comp.iter().map(|&v| w[v]).sum::<i64>(),
                                "{:?}",
                                p
                            );
                        }
                    }
                    7 => {
                        if path.is_some() {
                            lct.evert(a);
                            lct.expose(b);
                            assert_eq!(lct.collect_heavy_path(b), path.unwrap());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}
