//! 移植元: https://maspypy.github.io/library/graph/ds/dual_tree_monoid.hpp

use crate::ds::dual_segtree::DualSegtree;
use crate::graph::tree::Tree;
use ac_library::Monoid;
use std::ops::{Add, Sub};

// region: DualTreeMonoid requires=Tree,DualSegtree
/// 木のパス・部分木に作用を掛け、頂点(`EDGE = true` なら辺)1つの値を取る。
/// HLD の `lid` 順に並べた `DualSegtree` に載せる。辺の値は子側の頂点の位置に置く。
pub struct DualTreeMonoid<'a, T, M: Monoid, const EDGE: bool> {
    tree: &'a Tree<T>,
    seg: DualSegtree<M>,
}

impl<'a, T, M, const EDGE: bool> DualTreeMonoid<'a, T, M, EDGE>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    M: Monoid,
{
    pub fn new(tree: &'a Tree<T>) -> Self {
        Self {
            tree,
            seg: DualSegtree::new(tree.n),
        }
    }

    fn pos(&self, i: usize) -> usize {
        self.tree.lid[if EDGE { self.tree.e_to_v[i] } else { i }]
    }

    /// 頂点 i(`EDGE` なら辺 id i)にかかった作用の積。
    pub fn get(&mut self, i: usize) -> M::S {
        let p = self.pos(i);
        self.seg.get(p)
    }

    /// 全頂点(`EDGE` なら全辺)の値。
    pub fn get_all(&mut self) -> Vec<M::S> {
        let tmp = self.seg.get_all();
        (0..self.tree.n - EDGE as usize)
            .map(|i| tmp[self.pos(i)].clone())
            .collect()
    }

    pub fn apply_path(&mut self, u: usize, v: usize, x: M::S) {
        for (a, b) in self.tree.path_decomposition(u, v, EDGE) {
            self.seg.apply(a.min(b), a.max(b) + 1, x.clone());
        }
    }

    pub fn apply_subtree(&mut self, u: usize, x: M::S) {
        let (l, r) = (self.tree.lid[u], self.tree.rid[u]);
        self.seg.apply(l + EDGE as usize, r, x);
    }

    /// u の部分木の外側すべてに掛ける。
    pub fn apply_outtree(&mut self, u: usize, x: M::S) {
        let (l, r, e) = (self.tree.lid[u], self.tree.rid[u], EDGE as usize);
        self.seg.apply(e, l + e, x.clone());
        self.seg.apply(r, self.tree.n, x);
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::base::Graph;
    use crate::random::rng;
    use ac_library::Additive;

    fn run<const EDGE: bool>() {
        for _ in 0..200 {
            let n = 1 + rng(20) as usize;
            let mut g = Graph::<i64, false>::new(n);
            for v in 1..n {
                g.add(rng(v as u64) as usize, v, 0);
            }
            g.build();
            let tree = Tree::new(&g, rng(n as u64) as usize);
            let mut tm = DualTreeMonoid::<i64, Additive<i64>, EDGE>::new(&tree);
            let m = n - EDGE as usize;
            let mut val = vec![0i64; m];
            // 添字 i が指す頂点(辺なら子側の頂点)
            let node = |i: usize| if EDGE { tree.e_to_v[i] } else { i };
            for _ in 0..40 {
                let (u, v, x) = (rng(n as u64) as usize, rng(n as u64) as usize, rng(10) as i64);
                match rng(4) {
                    0 => {
                        tm.apply_path(u, v, x);
                        let path = tree.restore_path(u, v);
                        let c = tree.lca(u, v);
                        for i in 0..m {
                            if path.contains(&node(i)) && !(EDGE && node(i) == c) {
                                val[i] += x;
                            }
                        }
                    }
                    1 => {
                        tm.apply_subtree(u, x);
                        for i in 0..m {
                            if tree.in_subtree(node(i), u) && !(EDGE && node(i) == u) {
                                val[i] += x;
                            }
                        }
                    }
                    2 => {
                        tm.apply_outtree(u, x);
                        for i in 0..m {
                            // 辺の場合、u と親を結ぶ辺は部分木の外に数える
                            if !tree.in_subtree(node(i), u) || (EDGE && node(i) == u) {
                                val[i] += x;
                            }
                        }
                    }
                    _ => {
                        if m > 0 {
                            let i = rng(m as u64) as usize;
                            assert_eq!(tm.get(i), val[i]);
                        }
                    }
                }
            }
            assert_eq!(tm.get_all(), val);
        }
    }

    #[test]
    fn naive() {
        run::<false>();
        run::<true>();
    }
}
