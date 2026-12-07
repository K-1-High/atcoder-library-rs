//! 移植元: https://maspypy.github.io/library/ds/static_range_frequency.hpp

use rustc_hash::FxHashMap;
use std::hash::Hash;

// region: StaticRangeFrequency
/// 静的な列で「区間 [l, r) に x が何個あるか」を O(log n) で答える。
/// 値ごとに出現位置を昇順に並べ、二分探索する。値に番号を振る表は `FxHashMap`。
pub struct StaticRangeFrequency<T: Hash + Eq> {
    key: FxHashMap<T, usize>,
    indptr: Vec<usize>,
    pos: Vec<usize>,
}

impl<T: Hash + Eq + Clone> StaticRangeFrequency<T> {
    pub fn new(a: &[T]) -> Self {
        let mut key = FxHashMap::default();
        key.reserve(a.len());
        let dat: Vec<usize> = a
            .iter()
            .map(|x| {
                let k = key.len();
                *key.entry(x.clone()).or_insert(k)
            })
            .collect();
        let mut indptr = vec![0; key.len() + 1];
        for &k in &dat {
            indptr[k + 1] += 1;
        }
        for k in 0..key.len() {
            indptr[k + 1] += indptr[k];
        }
        let mut cur = indptr.clone();
        let mut pos = vec![0; a.len()];
        for (i, &k) in dat.iter().enumerate() {
            pos[cur[k]] = i;
            cur[k] += 1;
        }
        Self { key, indptr, pos }
    }

    /// 区間 [l, r) で x が k 番目(0 始まり)に現れる位置。無ければ None。O(log n)
    pub fn kth(&self, l: usize, r: usize, x: &T, k: usize) -> Option<usize> {
        let &k0 = self.key.get(x)?;
        let p = &self.pos[self.indptr[k0]..self.indptr[k0 + 1]];
        p.get(p.partition_point(|&i| i < l) + k).copied().filter(|&i| i < r)
    }

    pub fn query(&self, l: usize, r: usize, x: &T) -> usize {
        let Some(&k) = self.key.get(x) else { return 0 };
        let p = &self.pos[self.indptr[k]..self.indptr[k + 1]];
        p.partition_point(|&i| i < r) - p.partition_point(|&i| i < l)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        for n in [0, 1, 5, 50] {
            let a: Vec<u64> = (0..n).map(|_| rng(4)).collect();
            let f = StaticRangeFrequency::new(&a);
            for l in 0..=n {
                for r in l..=n {
                    for x in 0..5 {
                        let c = a[l..r].iter().filter(|&&y| y == x).count();
                        assert_eq!(f.query(l, r, &x), c);
                        for k in 0..=c {
                            let want = (l..r).filter(|&i| a[i] == x).nth(k);
                            assert_eq!(f.kth(l, r, &x, k), want);
                        }
                    }
                }
            }
        }
    }
}
