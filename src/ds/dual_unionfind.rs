//! 移植元: https://maspypy.github.io/library/ds/unionfind/dual_unionfind.hpp

use ac_library::Monoid;

// region: DualUnionFind
/// 成分全体に作用 `a` を掛ける `apply` と、1点の値 `get` を O(log n) 償却で行う Union-Find。
/// 併合のたびに新しい根を作り、2つの根をその子にするので、併合前の作用は混ざらない。
/// 作用は「先に掛けたものが左」(`get` は 古い作用 * 新しい作用)。
pub struct DualUnionFind<M: Monoid> {
    n_comp: usize,
    par: Vec<Option<usize>>,
    size: Vec<usize>,
    val: Vec<M::S>,
}

impl<M: Monoid> DualUnionFind<M> {
    pub fn new(n: usize) -> Self {
        Self {
            n_comp: n,
            par: vec![None; n],
            size: vec![1; n],
            val: vec![M::identity(); n],
        }
    }

    pub fn n_comp(&self) -> usize {
        self.n_comp
    }

    /// 根は頂点番号とは限らない(併合で作った内部の番号)。比較にだけ使う。
    pub fn leader(&mut self, x: usize) -> usize {
        let mut path = vec![];
        let mut r = x;
        while let Some(p) = self.par[r] {
            path.push(r);
            r = p;
        }
        // 根の直下以外を根へ付け替え、途中の作用を畳み込んでおく
        let mut prod = M::identity();
        for &v in path.iter().rev() {
            prod = M::binary_operation(&self.val[v], &prod);
            self.val[v] = prod.clone();
            self.par[v] = Some(r);
        }
        r
    }

    pub fn same(&mut self, x: usize, y: usize) -> bool {
        self.leader(x) == self.leader(y)
    }

    pub fn size(&mut self, x: usize) -> usize {
        let r = self.leader(x);
        self.size[r]
    }

    pub fn merge(&mut self, x: usize, y: usize) -> bool {
        let (x, y) = (self.leader(x), self.leader(y));
        if x == y {
            return false;
        }
        let z = self.par.len();
        self.par[x] = Some(z);
        self.par[y] = Some(z);
        self.par.push(None);
        self.size.push(self.size[x] + self.size[y]);
        self.val.push(M::identity());
        self.n_comp -= 1;
        true
    }

    pub fn apply(&mut self, x: usize, a: &M::S) {
        let r = self.leader(x);
        self.val[r] = M::binary_operation(&self.val[r], a);
    }

    pub fn get(&mut self, x: usize) -> M::S {
        let r = self.leader(x);
        if x == r {
            return self.val[r].clone();
        }
        M::binary_operation(&self.val[x], &self.val[r])
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Additive;

    #[test]
    fn naive() {
        let n = 20;
        let mut uf = DualUnionFind::<Additive<i64>>::new(n);
        let mut comp: Vec<usize> = (0..n).collect();
        let mut val = vec![0i64; n];
        for _ in 0..3000 {
            let (x, y) = (rng(n as u64) as usize, rng(n as u64) as usize);
            match rng(3) {
                0 => {
                    let (cx, cy) = (comp[x], comp[y]);
                    assert_eq!(uf.merge(x, y), cx != cy);
                    comp.iter_mut().filter(|c| **c == cy).for_each(|c| *c = cx);
                }
                1 => {
                    let a = rng(10) as i64;
                    uf.apply(x, &a);
                    for v in 0..n {
                        if comp[v] == comp[x] {
                            val[v] += a;
                        }
                    }
                }
                _ => {
                    assert_eq!(uf.get(x), val[x]);
                    assert_eq!(uf.size(x), comp.iter().filter(|&&c| c == comp[x]).count());
                }
            }
        }
    }
}
