//! 移植元: https://maspypy.github.io/library/ds/slide_split_sum.hpp

use super::removable_queue::RemovableHeap;

// region: SlideSplitSum requires=RemovableHeap
/// 多重集合を持ち、小さい方から k 個の和と残りの和を返す。
/// k の変化量の合計を D として、全体で O((操作数 + D) log n)。
#[derive(Default)]
pub struct SlideSplitSum {
    ql: RemovableHeap<i64>,
    qr: RemovableHeap<std::cmp::Reverse<i64>>,
    sl: i64,
    sr: i64,
}

impl SlideSplitSum {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.ql.len() + self.qr.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn in_left(&mut self, x: i64) -> bool {
        self.ql.peek().is_some_and(|&m| x <= m)
    }

    pub fn insert(&mut self, x: i64) {
        if self.in_left(x) {
            self.ql.push(x);
            self.sl += x;
        } else {
            self.qr.push(std::cmp::Reverse(x));
            self.sr += x;
        }
    }

    /// x が入っていることが前提。
    pub fn erase(&mut self, x: i64) {
        if self.in_left(x) {
            self.ql.remove(x);
            self.sl -= x;
        } else {
            self.qr.remove(std::cmp::Reverse(x));
            self.sr -= x;
        }
    }

    fn slide(&mut self, k: usize) {
        assert!(k <= self.len());
        while self.ql.len() < k {
            let std::cmp::Reverse(x) = self.qr.pop().unwrap();
            self.sr -= x;
            self.ql.push(x);
            self.sl += x;
        }
        while self.ql.len() > k {
            let x = self.ql.pop().unwrap();
            self.sl -= x;
            self.qr.push(std::cmp::Reverse(x));
            self.sr += x;
        }
    }

    /// (小さい方 k 個の和, 残りの和)
    pub fn query(&mut self, k: usize) -> (i64, i64) {
        self.slide(k);
        (self.sl, self.sr)
    }

    pub fn sum_low(&mut self, k: usize) -> i64 {
        self.query(k).0
    }

    pub fn sum_high(&mut self, k: usize) -> i64 {
        let n = self.len();
        self.query(n - k).1
    }

    /// 0-indexed で k 番目に小さい値。k >= len なら `None`。
    pub fn kth(&mut self, k: usize) -> Option<i64> {
        if k >= self.len() {
            return None;
        }
        self.slide(k);
        self.qr.peek().map(|r| r.0)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        let mut s = SlideSplitSum::new();
        let mut v: Vec<i64> = vec![];
        for _ in 0..3000 {
            if v.is_empty() || rng(3) > 0 {
                let x = rng(41) as i64 - 20;
                s.insert(x);
                v.push(x);
            } else {
                let x = v.swap_remove(rng(v.len() as u64) as usize);
                s.erase(x);
            }
            v.sort();
            let k = rng(v.len() as u64 + 1) as usize;
            let lo: i64 = v[..k].iter().sum();
            let hi: i64 = v[k..].iter().sum();
            assert_eq!(s.query(k), (lo, hi));
            assert_eq!(s.sum_high(v.len() - k), hi);
            assert_eq!(s.kth(k), v.get(k).copied());
            assert_eq!(s.sum_low(k), lo);
        }
    }
}
