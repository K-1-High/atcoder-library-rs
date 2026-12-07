//! 移植元: https://maspypy.github.io/library/ds/unionfind/rollback_potentialized_unionfind.hpp

use crate::alg::group::Group;
use crate::ds::rollback_array::RollbackArray;
use crate::ds::rollback_unionfind::UfNode;

// region: RollbackPotentializedUnionFind requires=Group,RollbackUnionFind
/// 巻き戻しできる重み付き Union-Find。`merge(frm, to, x)` は `P[to] = P[frm] * x` を足す
/// (PotentializedUnionFind と同じ向き)。経路圧縮はせず 1回 O(log n)。
pub struct RollbackPotentializedUnionFind<G: Group> {
    dat: RollbackArray<(UfNode, G::S)>,
}

impl<G: Group> RollbackPotentializedUnionFind<G> {
    pub fn new(n: usize) -> Self {
        Self {
            dat: RollbackArray::new(vec![(UfNode::Root { size: 1 }, G::identity()); n]),
        }
    }

    /// (根, P[根]^{-1} P[v])
    pub fn get(&self, mut v: usize) -> (usize, G::S) {
        let mut val = G::identity();
        while let (UfNode::Child { parent }, x) = self.dat.get(v) {
            val = G::binary_operation(x, &val);
            v = *parent;
        }
        (v, val)
    }

    /// 同じ成分なら `Some(P[u]^{-1} P[v])`、違えば `None`。
    pub fn get_path(&self, u: usize, v: usize) -> Option<G::S> {
        let (ru, xu) = self.get(u);
        let (rv, xv) = self.get(v);
        (ru == rv).then(|| G::binary_operation(&G::inverse(&xu), &xv))
    }

    pub fn time(&self) -> usize {
        self.dat.time()
    }

    pub fn rollback(&mut self, t: usize) {
        self.dat.rollback(t);
    }

    fn size_of(&self, r: usize) -> usize {
        match self.dat.get(r).0 {
            UfNode::Root { size } => size,
            UfNode::Child { .. } => unreachable!(),
        }
    }

    pub fn merge(&mut self, frm: usize, to: usize, x: G::S) -> bool {
        let (mut v1, mut x1) = self.get(frm);
        let (mut v2, mut x2) = self.get(to);
        if v1 == v2 {
            return false;
        }
        let (mut s1, mut s2) = (self.size_of(v1), self.size_of(v2));
        let mut x = x;
        if s1 < s2 {
            std::mem::swap(&mut s1, &mut s2);
            std::mem::swap(&mut v1, &mut v2);
            std::mem::swap(&mut x1, &mut x2);
            x = G::inverse(&x);
        }
        let x = G::binary_operation(&G::binary_operation(&x1, &x), &G::inverse(&x2));
        self.dat.set(v2, (UfNode::Child { parent: v1 }, x));
        self.dat.set(v1, (UfNode::Root { size: s1 + s2 }, G::identity()));
        true
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ds::potentialized_unionfind::PotentializedUnionFind;
    use crate::random::rng;
    use ac_library::Additive;

    #[test]
    fn naive() {
        let n = 15;
        let mut uf = RollbackPotentializedUnionFind::<Additive<i64>>::new(n);
        let mut hist: Vec<(usize, usize, i64)> = vec![];
        let mut stamps = vec![];
        for _ in 0..1500 {
            match rng(4) {
                0 if !stamps.is_empty() => {
                    let (t, h) = stamps.swap_remove(rng(stamps.len() as u64) as usize);
                    uf.rollback(t);
                    hist.truncate(h);
                    stamps.retain(|&(_, hh)| hh <= h);
                }
                1 => stamps.push((uf.time(), hist.len())),
                _ => {
                    let (a, b, x) = (rng(n as u64) as usize, rng(n as u64) as usize, rng(9) as i64 - 4);
                    if uf.merge(a, b, x) {
                        hist.push((a, b, x));
                    }
                }
            }
            let mut p = PotentializedUnionFind::<Additive<i64>>::new(n);
            for &(a, b, x) in &hist {
                p.merge(a, b, x);
            }
            for u in 0..n {
                for v in 0..n {
                    assert_eq!(uf.get_path(u, v), p.get_path(u, v));
                }
            }
        }
    }
}
