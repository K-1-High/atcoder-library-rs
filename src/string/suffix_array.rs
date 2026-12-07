//! 移植元: https://maspypy.github.io/library/string/suffix_array.hpp

use crate::ds::sparse_table::SparseTable;
use ac_library::{Min, lcp_array_arbitrary, suffix_array_arbitrary};

// region: SuffixArray requires=SparseTable
/// 接尾辞配列に、任意の2つの接尾辞の LCP を O(1) で答える機能を足したもの。
/// 配列そのものは ac-library-rs で作る。`sa[i]` = 辞書順 i 番目の接尾辞の開始位置、`isa` はその逆。
pub struct SuffixArray {
    pub sa: Vec<usize>,
    pub isa: Vec<usize>,
    /// `lcp[i]` = lcp(sa[i], sa[i+1])。長さ n - 1
    pub lcp: Vec<usize>,
    st: SparseTable<Min<usize>>,
}

impl SuffixArray {
    pub fn new<T: Ord>(s: &[T]) -> Self {
        assert!(!s.is_empty());
        let sa = suffix_array_arbitrary(s);
        let lcp = lcp_array_arbitrary(s, &sa);
        let mut isa = vec![0; s.len()];
        sa.iter().enumerate().for_each(|(i, &p)| isa[p] = i);
        let st = SparseTable::from(lcp.clone());
        Self { sa, isa, lcp, st }
    }

    /// s[i..] と s[j..] の最長共通接頭辞の長さ。
    pub fn lcp(&self, i: usize, j: usize) -> usize {
        let n = self.sa.len();
        if i == n || j == n {
            return 0;
        }
        if i == j {
            return n - i;
        }
        let (a, b) = (self.isa[i].min(self.isa[j]), self.isa[i].max(self.isa[j]));
        self.st.prod(a, b)
    }

    /// s[i..] との LCP が k 以上の接尾辞の、sa 上の範囲 [a, b)。O(log n)。k > n - i なら空。
    pub fn lcp_range(&self, i: usize, k: usize) -> (usize, usize) {
        let p = self.isa[i];
        let n = self.sa.len();
        if k > n - i {
            // s[i..] 自身が短すぎて、どの接尾辞とも k 文字一致しない
            return (p, p);
        }
        // [a, p) の lcp の最小が k 以上となる最小の a
        let (mut lo, mut hi) = (0, p);
        while lo < hi {
            let m = (lo + hi) / 2;
            if self.st.prod(m, p) >= k { hi = m } else { lo = m + 1 }
        }
        let a = lo;
        let (mut lo, mut hi) = (p, n - 1);
        while lo < hi {
            let m = (lo + hi).div_ceil(2);
            if self.st.prod(p, m) >= k { lo = m } else { hi = m - 1 }
        }
        (a, lo + 1)
    }

    /// パターン t が s に現れる位置の、sa 上の半開区間 [a, b)。幅が出現回数で、
    /// `sa[a..b]` が出現位置(昇順ではない)。s は `new` に渡したもの。O(|t| log n)。
    pub fn find<T: Ord>(&self, s: &[T], t: &[T]) -> (usize, usize) {
        // 接尾辞の先頭 |t| 文字と t を比べた結果で二分探索する(短い接尾辞は t より小さい扱い)
        let cmp = |p: usize| s[p..].iter().take(t.len()).cmp(t.iter());
        let a = self.sa.partition_point(|&p| cmp(p).is_lt());
        let b = self.sa.partition_point(|&p| cmp(p).is_le());
        (a, b)
    }

    /// s[l1..r1) と s[l2..r2) の辞書順比較。
    pub fn compare(&self, l1: usize, r1: usize, l2: usize, r2: usize) -> std::cmp::Ordering {
        let (n1, n2) = (r1 - l1, r2 - l2);
        let k = self.lcp(l1, l2).min(n1).min(n2);
        if k == n1 || k == n2 {
            return n1.cmp(&n2);
        }
        self.isa[l1 + k].cmp(&self.isa[l2 + k])
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        for _ in 0..200 {
            let n = 1 + rng(20) as usize;
            let s: Vec<u8> = (0..n).map(|_| b'a' + rng(2) as u8).collect();
            let sa = SuffixArray::new(&s);
            let lcp = |i: usize, j: usize| s[i..].iter().zip(&s[j..]).take_while(|(a, b)| a == b).count();
            for i in 0..=n {
                for j in 0..=n {
                    assert_eq!(sa.lcp(i, j), lcp(i, j));
                }
            }
            for i in 0..n {
                let k = rng(5) as usize;
                let (a, b) = sa.lcp_range(i, k);
                for (r, &p) in sa.sa.iter().enumerate() {
                    assert_eq!((a..b).contains(&r), lcp(i, p) >= k);
                }
            }
            for _ in 0..10 {
                let m = 1 + rng(4) as usize;
                let t: Vec<u8> = (0..m).map(|_| b'a' + rng(2) as u8).collect();
                let (a, b) = sa.find(&s, &t);
                let mut got: Vec<usize> = sa.sa[a..b].to_vec();
                got.sort();
                let want: Vec<usize> = (0..n).filter(|&i| s[i..].starts_with(&t)).collect();
                assert_eq!(got, want);
            }
            for _ in 0..30 {
                let (l1, l2) = (rng(n as u64) as usize, rng(n as u64) as usize);
                let (r1, r2) = (
                    l1 + rng((n - l1) as u64 + 1) as usize,
                    l2 + rng((n - l2) as u64 + 1) as usize,
                );
                assert_eq!(sa.compare(l1, r1, l2, r2), s[l1..r1].cmp(&s[l2..r2]));
            }
        }
    }
}
