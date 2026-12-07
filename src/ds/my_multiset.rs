//! 移植元: https://maspypy.github.io/library/ds/my_multiset.hpp

use crate::ds::dynamic_segtree_sparse::DynamicSegtreeSparse;
use ac_library::Monoid;

// region: MyMultiset requires=DynamicSegtreeSparse
pub struct CntSum;
impl Monoid for CntSum {
    /// (個数, 和)
    type S = (i64, i128);
    fn identity() -> (i64, i128) {
        (0, 0)
    }
    fn binary_operation(a: &(i64, i128), b: &(i64, i128)) -> (i64, i128) {
        (a.0 + b.0, a.1 + b.1)
    }
}

/// 整数の多重集合。値は [-2^60, 2^60)。小さい方から k 個の和、k 番目の値などを O(log) で答える。
/// 疎な動的セグ木(値 1 種類につきノード 1 つ)の上に作るので座標圧縮が要らず、`PERSISTENT = true` なら過去の版も残る。
/// 集合は根 `usize` で表し、`add` の戻り値で受け取り直す。
pub struct MyMultiset<const PERSISTENT: bool> {
    seg: DynamicSegtreeSparse<CntSum, PERSISTENT>,
}

const INF: i64 = 1 << 60;

impl<const PERSISTENT: bool> Default for MyMultiset<PERSISTENT> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const PERSISTENT: bool> MyMultiset<PERSISTENT> {
    pub fn new() -> Self {
        Self {
            seg: DynamicSegtreeSparse::new(-INF, INF),
        }
    }

    pub fn new_root(&self) -> usize {
        self.seg.new_root()
    }

    /// 値 x を cnt 個足す(負なら取り除く)。
    pub fn add(&mut self, root: usize, x: i64, cnt: i64) -> usize {
        self.seg.multiply(root, x, (cnt, x as i128 * cnt as i128))
    }

    /// 値が [l, r) の (個数, 和)
    pub fn range(&self, root: usize, l: i64, r: i64) -> (i64, i128) {
        self.seg.prod(root, l..r)
    }

    pub fn all(&self, root: usize) -> (i64, i128) {
        self.seg.prod(root, -INF..INF)
    }

    /// (小さい方から k 番目(0-indexed)の値, 小さい方 k 個の和)。k = 個数 なら値は `None`。
    pub fn prefix_kth(&self, root: usize, k: i64) -> (Option<i64>, i128) {
        let (cnt, sum) = self.all(root);
        assert!(0 <= k && k <= cnt);
        if k == cnt {
            return (None, sum);
        }
        let key = self.seg.max_right(root, -INF, |e| e.0 <= k);
        let (c, s) = self.seg.prod(root, -INF..key);
        (Some(key), s + key as i128 * (k - c) as i128)
    }

    /// (大きい方から k 番目(0-indexed)の値, 大きい方 k 個の和)。k = 個数 なら値は `None`。
    pub fn suffix_kth(&self, root: usize, k: i64) -> (Option<i64>, i128) {
        let (cnt, sum) = self.all(root);
        assert!(0 <= k && k <= cnt);
        if k == cnt {
            return (None, sum);
        }
        let (a, b) = self.prefix_kth(root, cnt - 1 - k);
        let a = a.unwrap();
        (Some(a), sum - b - a as i128)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        let mut ms = MyMultiset::<false>::new();
        let mut root = ms.new_root();
        let mut v: Vec<i64> = vec![];
        for _ in 0..1000 {
            if v.is_empty() || rng(3) > 0 {
                let x = rng(2001) as i64 - 1000;
                root = ms.add(root, x, 1);
                v.push(x);
            } else {
                let x = v.swap_remove(rng(v.len() as u64) as usize);
                root = ms.add(root, x, -1);
            }
            v.sort();
            let n = v.len();
            let k = rng(n as u64 + 1) as usize;
            let lo: i128 = v[..k].iter().map(|&x| x as i128).sum();
            let hi: i128 = v[n - k..].iter().map(|&x| x as i128).sum();
            assert_eq!(ms.prefix_kth(root, k as i64), (v.get(k).copied(), lo));
            assert_eq!(ms.suffix_kth(root, k as i64), ((k < n).then(|| v[n - 1 - k]), hi));
            assert_eq!(
                ms.range(root, -10, 10).0,
                v.iter().filter(|&&x| (-10..10).contains(&x)).count() as i64
            );
        }
    }
}
