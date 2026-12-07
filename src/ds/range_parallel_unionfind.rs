//! 移植元: https://maspypy.github.io/library/ds/unionfind/parallel_unionfind.hpp

use ac_library::Dsu;

// region: RangeParallelUnionFind
/// 「区間 [l1, r1) と [l2, r2) を位置ごとに併合する」を O(log n) 償却で行う Union-Find。
/// 段 k の Dsu で「長さ 2^k の区間どうしが同じ」を持ち、同じでなかったときだけ半分ずつ下ろす。
/// 下ろした先で実際に別の成分がくっついたら `f(新しい根, 吸収された根)` を呼ぶ。
pub struct RangeParallelUnionFind {
    n_comp: usize,
    ufs: Vec<Dsu>,
}

impl RangeParallelUnionFind {
    pub fn new(n: usize) -> Self {
        let mut log = 1;
        while (1 << log) < n {
            log += 1;
        }
        let ufs = (0..log).map(|i| Dsu::new((n + 1).saturating_sub(1 << i))).collect();
        Self { n_comp: n, ufs }
    }

    pub fn n_comp(&self) -> usize {
        self.n_comp
    }

    pub fn leader(&mut self, i: usize) -> usize {
        self.ufs[0].leader(i)
    }

    pub fn same(&mut self, i: usize, j: usize) -> bool {
        self.ufs[0].same(i, j)
    }

    /// [l1, l1 + len) と [l2, l2 + len) を位置ごとに併合する。
    pub fn merge_range(&mut self, l1: usize, l2: usize, len: usize, mut f: impl FnMut(usize, usize)) {
        match len {
            0 => {}
            1 => self.merge_inner(0, l1, l2, &mut f),
            _ => {
                let k = (len - 1).ilog2() as usize;
                self.merge_inner(k, l1, l2, &mut f);
                self.merge_inner(k, l1 + len - (1 << k), l2 + len - (1 << k), &mut f);
            }
        }
    }

    pub fn merge(&mut self, i: usize, j: usize, mut f: impl FnMut(usize, usize)) {
        self.merge_inner(0, i, j, &mut f);
    }

    fn merge_inner(&mut self, k: usize, l1: usize, l2: usize, f: &mut impl FnMut(usize, usize)) {
        if k == 0 {
            let (a, b) = (self.ufs[0].leader(l1), self.ufs[0].leader(l2));
            if a == b {
                return;
            }
            let c = self.ufs[0].merge(a, b);
            self.n_comp -= 1;
            // a, b のうち新しい根 c でない方が吸収された側(xor で取り出せるので分岐が要らない)
            return f(c, a ^ b ^ c);
        }
        if self.ufs[k].same(l1, l2) {
            return;
        }
        self.ufs[k].merge(l1, l2);
        let h = 1 << (k - 1);
        self.merge_inner(k - 1, l1, l2, f);
        self.merge_inner(k - 1, l1 + h, l2 + h, f);
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        for n in [1, 2, 7, 30] {
            let mut uf = RangeParallelUnionFind::new(n);
            let mut d = Dsu::new(n);
            let mut cnt = n;
            for _ in 0..200 {
                let len = rng(n as u64 + 1) as usize;
                let l1 = rng((n - len) as u64 + 1) as usize;
                let l2 = rng((n - len) as u64 + 1) as usize;
                let mut called = 0;
                uf.merge_range(l1, l2, len, |_, _| called += 1);
                let before = cnt;
                for i in 0..len {
                    if !d.same(l1 + i, l2 + i) {
                        d.merge(l1 + i, l2 + i);
                        cnt -= 1;
                    }
                }
                assert_eq!(called, before - cnt);
                assert_eq!(uf.n_comp(), cnt);
                for i in 0..n {
                    for j in 0..n {
                        assert_eq!(uf.same(i, j), d.same(i, j));
                    }
                }
            }
        }
    }
}
