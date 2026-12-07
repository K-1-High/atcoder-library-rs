//! 移植元: https://maspypy.github.io/library/ds/unionfind/potentialized_unionfind.hpp

use crate::alg::group::Group;

// region: PotentializedUnionFind requires=Group
/// 重み付き Union-Find。各頂点のポテンシャル `P[v]` の「差」だけを管理する。
/// 差は群 `G` の元で、`merge(frm, to, x)` は `P[to] = P[frm] * x`(`G` の演算で frm のあとに x)
/// という条件を足す。可換群(`Additive<i64>` など)なら `P[to] - P[frm] = x`。
/// C++ の `get_path` は `(bool, E)` を返していたが、別の成分なら `None` にした。
pub struct PotentializedUnionFind<G: Group> {
    n_comp: usize,
    vals: Vec<G::S>,
    par: Vec<usize>,
    size: Vec<usize>,
}

impl<G: Group> PotentializedUnionFind<G> {
    pub fn new(n: usize) -> Self {
        PotentializedUnionFind {
            n_comp: n,
            vals: vec![G::identity(); n],
            par: (0..n).collect(),
            size: vec![1; n],
        }
    }

    pub fn n_comp(&self) -> usize {
        self.n_comp
    }

    /// v の成分の大きさ。
    pub fn size(&mut self, v: usize) -> usize {
        let r = self.get(v).0;
        self.size[r]
    }

    /// (根, P[根]^{-1} P[v])。経路を半分に縮めながら辿る。
    pub fn get(&mut self, mut v: usize) -> (usize, G::S) {
        let mut res = G::identity();
        while v != self.par[v] {
            let p = self.par[v];
            res = G::binary_operation(&self.vals[v], &res);
            res = G::binary_operation(&self.vals[p], &res);
            self.vals[v] = G::binary_operation(&self.vals[p], &self.vals[v]);
            self.par[v] = self.par[p];
            v = self.par[v];
        }
        (v, res)
    }

    /// 同じ成分なら `Some(P[u]^{-1} P[v])`(可換群なら `P[v] - P[u]`)、違えば `None`。
    pub fn get_path(&mut self, u: usize, v: usize) -> Option<G::S> {
        let (ru, xu) = self.get(u);
        let (rv, xv) = self.get(v);
        (ru == rv).then(|| G::binary_operation(&G::inverse(&xu), &xv))
    }

    /// `P[to] = P[frm] * x` を足す。すでに同じ成分なら何もせず false
    /// (矛盾していないかは `get_path` で確かめる)。
    pub fn merge(&mut self, frm: usize, to: usize, x: G::S) -> bool {
        let (mut v1, mut x1) = self.get(frm);
        let (mut v2, mut x2) = self.get(to);
        if v1 == v2 {
            return false;
        }
        let mut x = x;
        if self.size[v1] < self.size[v2] {
            std::mem::swap(&mut v1, &mut v2);
            std::mem::swap(&mut x1, &mut x2);
            x = G::inverse(&x);
        }
        let x = G::binary_operation(&G::binary_operation(&x1, &x), &G::inverse(&x2));
        self.vals[v2] = x;
        self.par[v2] = v1;
        self.size[v1] += self.size[v2];
        self.n_comp -= 1;
        true
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::monoid::Affine;
    use ac_library::{Additive, ModInt998244353 as Mint, Monoid};

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn matches_hidden_potentials() {
        let mut s = 99991u64;
        let n = 40;
        // 答えになる隠れたポテンシャルを先に決め、それと矛盾しない差だけを merge する
        let p: Vec<i64> = (0..n).map(|_| (xorshift(&mut s) % 1000) as i64 - 500).collect();
        let pa: Vec<(Mint, Mint)> = (0..n)
            .map(|_| (Mint::new(xorshift(&mut s) % 100 + 1), Mint::new(xorshift(&mut s) % 100)))
            .collect();
        let mut uf: PotentializedUnionFind<Additive<i64>> = PotentializedUnionFind::new(n);
        let mut ua: PotentializedUnionFind<Affine<Mint>> = PotentializedUnionFind::new(n);
        let mut comp: Vec<usize> = (0..n).collect();

        for _ in 0..200 {
            let (a, b) = (
                (xorshift(&mut s) % n as u64) as usize,
                (xorshift(&mut s) % n as u64) as usize,
            );
            if xorshift(&mut s) % 2 == 0 {
                let merged = uf.merge(a, b, p[b] - p[a]);
                // Affine: P[b] = P[a] ∘ x なので x = P[a]^{-1} ∘ P[b]
                let x = Affine::<Mint>::binary_operation(&Affine::<Mint>::inverse(&pa[a]), &pa[b]);
                assert_eq!(ua.merge(a, b, x), merged);
                assert_eq!(merged, comp[a] != comp[b]);
                let (ca, cb) = (comp[a], comp[b]);
                comp.iter_mut().filter(|c| **c == cb).for_each(|c| *c = ca);
            }
            let same = comp[a] == comp[b];
            assert_eq!(uf.get_path(a, b), same.then(|| p[b] - p[a]));
            let want = Affine::<Mint>::binary_operation(&Affine::<Mint>::inverse(&pa[a]), &pa[b]);
            assert_eq!(ua.get_path(a, b), same.then_some(want));
            assert_eq!(uf.size(a), comp.iter().filter(|&&c| c == comp[a]).count());
        }
        let mut roots = comp.clone();
        roots.sort();
        roots.dedup();
        assert_eq!(uf.n_comp(), roots.len());
    }
}
