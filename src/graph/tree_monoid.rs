//! 移植元: https://maspypy.github.io/library/graph/ds/tree_monoid.hpp

use crate::alg::monoid::Reverse;
use crate::graph::tree::Tree;
use ac_library::{Monoid, Segtree};
use std::ops::{Add, Sub};

// region: TreeMonoid requires=Tree,Reverse
/// 木の頂点(`EDGE = false`)または辺(`EDGE = true`)に値を載せ、パス・部分木の積を
/// O(log^2 n) で求める。HLD の `lid` 順に並べた `Segtree` に載せ、パスは
/// `path_decomposition` の区間ごとに積を取る。
/// 上り区間は逆順に掛ける必要があるので、演算を反転した `Reverse<M>` のセグ木も持つ
/// (C++ は可換なら省略するが、ACL の `Monoid` には可換かどうかの情報が無いので常に持つ)。
/// 辺の値は子側の頂点の位置に置くので、根の位置は単位元。
pub struct TreeMonoid<'a, T, M: Monoid, const EDGE: bool> {
    tree: &'a Tree<T>,
    seg: Segtree<M>,
    seg_r: Segtree<Reverse<M>>,
}

impl<'a, T, M, const EDGE: bool> TreeMonoid<'a, T, M, EDGE>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    M: Monoid,
{
    /// `f(i)` は頂点 i(`EDGE` なら辺 id i)の初期値。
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
        TreeMonoid {
            tree,
            seg: Segtree::from(dat.clone()),
            seg_r: Segtree::from(dat),
        }
    }

    fn pos(&self, i: usize) -> usize {
        let v = if EDGE { self.tree.e_to_v[i] } else { i };
        self.tree.lid[v]
    }

    /// 頂点 i(`EDGE` なら辺 id i)の値を x にする。
    pub fn set(&mut self, i: usize, x: M::S) {
        let p = self.pos(i);
        self.seg.set(p, x.clone());
        self.seg_r.set(p, x);
    }

    pub fn get(&self, i: usize) -> M::S {
        self.seg.get(self.pos(i))
    }

    /// lid 上の閉区間 [a, b](a > b なら上り)の積。
    fn get_prod(&self, a: usize, b: usize) -> M::S {
        if a <= b {
            self.seg.prod(a..=b)
        } else {
            self.seg_r.prod(b..=a)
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

    /// u の部分木の積(`EDGE` なら u と親を結ぶ辺は含まない)。`root` を渡すと、
    /// 根を `root` に付け替えたときの部分木。積の順番は lid 順なので、非可換なモノイドでは注意。
    pub fn prod_subtree(&self, u: usize, root: Option<usize>) -> M::S {
        let t = self.tree;
        match root {
            Some(r) if r == u => self.prod_all(),
            Some(r) if t.in_subtree(r, u) => {
                assert!(!EDGE, "辺に値を載せた場合の根の付け替えは未対応(C++ も同じ)");
                let c = t.jump(u, r, 1).unwrap();
                M::binary_operation(&self.seg.prod(..t.lid[c]), &self.seg.prod(t.rid[c]..))
            }
            _ => self.seg.prod(t.lid[u] + EDGE as usize..t.rid[u]),
        }
    }

    pub fn prod_all(&self) -> M::S {
        self.seg.all_prod()
    }

    /// u→v のパス上で `check(prod_path(u, x))` が true になる最後の頂点 x。
    /// `check` は単調(途中で false になったらそれ以降も false)であること。
    /// u だけでも false なら `None`(`EDGE` なら単位元で false のとき)。
    pub fn max_path(&self, check: impl Fn(&M::S) -> bool, u: usize, v: usize) -> Option<usize> {
        if EDGE {
            return self.max_path_edge(check, u, v);
        }
        if !check(&self.prod_path(u, u)) {
            return None;
        }
        let t = self.tree;
        let mut u = u;
        let mut val = M::identity();
        for (a, b) in t.path_decomposition(u, v, false) {
            let x = self.get_prod(a, b);
            let next = M::binary_operation(&val, &x);
            if check(&next) {
                val = next;
                u = t.order[b];
                continue;
            }
            let check_tmp = |x: &M::S| check(&M::binary_operation(&val, x));
            if a <= b {
                let i = self.seg.max_right(a, check_tmp);
                return Some(if i == a { u } else { t.order[i - 1] });
            }
            let i = self.seg_r.min_left(a + 1, check_tmp);
            return Some(if i == a + 1 { u } else { t.order[i] });
        }
        Some(v)
    }

    fn max_path_edge(&self, check: impl Fn(&M::S) -> bool, u: usize, v: usize) -> Option<usize> {
        if !check(&M::identity()) {
            return None;
        }
        let t = self.tree;
        let lca = t.lca(u, v);
        let mut u = u;
        let mut val = M::identity();
        // 上り: u から lca まで
        for (a, b) in t.path_decomposition(u, lca, true) {
            let x = self.get_prod(a, b);
            let next = M::binary_operation(&val, &x);
            if check(&next) {
                val = next;
                u = t.parent[t.order[b]].unwrap();
                continue;
            }
            let i = self
                .seg_r
                .min_left(a + 1, |x: &M::S| check(&M::binary_operation(&val, x)));
            return Some(if i == a + 1 { u } else { t.parent[t.order[i]].unwrap() });
        }
        // 下り: lca から v まで
        for (a, b) in t.path_decomposition(lca, v, true) {
            let x = self.get_prod(a, b);
            let next = M::binary_operation(&val, &x);
            if check(&next) {
                val = next;
                u = t.order[b];
                continue;
            }
            let i = self.seg.max_right(a, |x: &M::S| check(&M::binary_operation(&val, x)));
            return Some(if i == a { u } else { t.order[i - 1] });
        }
        Some(v)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::monoid::RollingHash;
    use crate::graph::base::Graph;
    use ac_library::Additive;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn random_tree(s: &mut u64, n: usize) -> Graph<i64, false> {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            perm.swap(i, (xorshift(s) % (i as u64 + 1)) as usize);
        }
        let mut g = Graph::new(n);
        for i in 1..n {
            g.add(perm[(xorshift(s) % i as u64) as usize], perm[i], 1);
        }
        g.build();
        g
    }

    /// パス上の辺 id を u 側から順に並べる
    fn path_edges(t: &Tree<i64>, u: usize, v: usize) -> Vec<usize> {
        let p = t.restore_path(u, v);
        p.windows(2)
            .map(|w| {
                let child = if t.parent[w[0]] == Some(w[1]) { w[0] } else { w[1] };
                t.v_to_e[child].unwrap()
            })
            .collect()
    }

    #[test]
    fn path_and_subtree_products_match_naive() {
        let mut s = 4242u64;
        for _ in 0..10 {
            let n = 30;
            let g = random_tree(&mut s, n);
            let t = Tree::new(&g, (xorshift(&mut s) % n as u64) as usize);
            let mut vval: Vec<u64> = (0..n).map(|_| xorshift(&mut s) % 3).collect();
            let mut eval: Vec<u64> = (0..n - 1).map(|_| xorshift(&mut s) % 3).collect();
            let mut tv: TreeMonoid<i64, RollingHash, false> =
                TreeMonoid::new(&t, |v| RollingHash::from_element(vval[v]));
            let mut te: TreeMonoid<i64, RollingHash, true> =
                TreeMonoid::new(&t, |e| RollingHash::from_element(eval[e]));
            let mut sv: TreeMonoid<i64, Additive<i64>, false> = TreeMonoid::new(&t, |v| vval[v] as i64);
            let mut se: TreeMonoid<i64, Additive<i64>, true> = TreeMonoid::new(&t, |e| eval[e] as i64);
            let fold = |xs: &mut dyn Iterator<Item = u64>| {
                xs.fold(RollingHash::identity(), |acc, x| {
                    RollingHash::binary_operation(&acc, &RollingHash::from_element(x))
                })
            };

            for _ in 0..300 {
                let (u, v) = (
                    (xorshift(&mut s) % n as u64) as usize,
                    (xorshift(&mut s) % n as u64) as usize,
                );
                if xorshift(&mut s) % 5 == 0 {
                    let x = xorshift(&mut s) % 3;
                    vval[u] = x;
                    tv.set(u, RollingHash::from_element(x));
                    sv.set(u, x as i64);
                    if u < n - 1 {
                        eval[u] = x;
                        te.set(u, RollingHash::from_element(x));
                        se.set(u, x as i64);
                    }
                }
                let path = t.restore_path(u, v);
                let pe = path_edges(&t, u, v);
                assert_eq!(tv.prod_path(u, v), fold(&mut path.iter().map(|&x| vval[x])));
                assert_eq!(te.prod_path(u, v), fold(&mut pe.iter().map(|&e| eval[e])));

                // 部分木(根の付け替えあり): w が入るのは w→root のパスが u を通るとき
                let sub: Vec<usize> = (0..n).filter(|&w| t.restore_path(w, v).contains(&u)).collect();
                let want: i64 = sub.iter().map(|&w| vval[w] as i64).sum();
                assert_eq!(sv.prod_subtree(u, Some(v)), want);
                let sub0: Vec<usize> = t.collect_subtree(u);
                assert_eq!(
                    sv.prod_subtree(u, None),
                    sub0.iter().map(|&w| vval[w] as i64).sum::<i64>()
                );
                let want_e: i64 = sub0
                    .iter()
                    .filter(|&&w| w != u)
                    .map(|&w| eval[t.v_to_e[w].unwrap()] as i64)
                    .sum();
                assert_eq!(se.prod_subtree(u, None), want_e);

                // max_path: パスを u 側から足していき、和が k 以下である最後の頂点
                let k = (xorshift(&mut s) % 8) as i64;
                let mut acc = 0;
                let mut last = None;
                for &x in &path {
                    acc += vval[x] as i64;
                    if acc > k {
                        break;
                    }
                    last = Some(x);
                }
                assert_eq!(sv.max_path(|&x| x <= k, u, v), last);
                let (mut acc, mut last) = (0, Some(u));
                for (i, &e) in pe.iter().enumerate() {
                    acc += eval[e] as i64;
                    if acc > k {
                        break;
                    }
                    last = Some(path[i + 1]);
                }
                assert_eq!(se.max_path(|&x| x <= k, u, v), last);
            }
        }
    }
}
