//! 移植元: https://maspypy.github.io/library/ds/fastset.hpp

// region: FastSet
/// [0, n) の整数集合を 64 分木のビット列で持つ。挿入・削除・「x 以上の最小」「x 以下の最大」が
/// O(log_64 n)(n = 10^6 でも 4 段)。`BTreeSet<usize>` より定数倍がかなり軽い。
/// C++ の「無ければ n / -1」は `None` にした。
#[derive(Clone, Debug)]
pub struct FastSet {
    n: usize,
    seg: Vec<Vec<u64>>,
}

impl FastSet {
    const B: usize = 64;

    /// 空集合。
    pub fn new(n: usize) -> Self {
        let mut seg = Vec::new();
        let mut m = n;
        loop {
            seg.push(vec![0u64; m.div_ceil(Self::B)]);
            m = m.div_ceil(Self::B);
            if m <= 1 {
                break;
            }
        }
        FastSet { n, seg }
    }

    /// `f(i)` が true の i を入れた集合を O(n / 64) で作る。
    pub fn from_fn(n: usize, f: impl Fn(usize) -> bool) -> Self {
        let mut s = Self::new(n);
        for i in (0..n).filter(|&i| f(i)) {
            s.seg[0][i / Self::B] |= 1 << (i % Self::B);
        }
        for h in 0..s.seg.len() - 1 {
            for i in 0..s.seg[h].len() {
                if s.seg[h][i] != 0 {
                    s.seg[h + 1][i / Self::B] |= 1 << (i % Self::B);
                }
            }
        }
        s
    }

    pub fn size(&self) -> usize {
        self.n
    }

    pub fn contains(&self, i: usize) -> bool {
        assert!(i < self.n);
        self.seg[0][i / Self::B] & (1 << (i % Self::B)) != 0
    }

    pub fn insert(&mut self, mut i: usize) {
        assert!(i < self.n);
        for level in self.seg.iter_mut() {
            level[i / Self::B] |= 1 << (i % Self::B);
            i /= Self::B;
        }
    }

    pub fn remove(&mut self, mut i: usize) {
        assert!(i < self.n);
        // 下の段のブロックが空になったときだけ、上の段のビットも落とす
        let mut still = 0u64;
        for level in self.seg.iter_mut() {
            level[i / Self::B] &= !(1 << (i % Self::B));
            level[i / Self::B] |= still << (i % Self::B);
            still = (level[i / Self::B] != 0) as u64;
            i /= Self::B;
        }
    }

    /// i 以上の最小の要素。
    pub fn next(&self, i: usize) -> Option<usize> {
        let mut i = i;
        for h in 0..self.seg.len() {
            if i / Self::B >= self.seg[h].len() {
                return None;
            }
            let d = self.seg[h][i / Self::B] >> (i % Self::B);
            if d == 0 {
                i = i / Self::B + 1;
                continue;
            }
            i += d.trailing_zeros() as usize;
            for g in (0..h).rev() {
                i = i * Self::B + self.seg[g][i].trailing_zeros() as usize;
            }
            return Some(i);
        }
        None
    }

    /// i 以下の最大の要素(i ≥ n なら全体の最大)。
    pub fn prev(&self, i: usize) -> Option<usize> {
        if self.n == 0 {
            return None;
        }
        let mut i = i.min(self.n - 1) as isize;
        for h in 0..self.seg.len() {
            if i < 0 {
                return None;
            }
            let iu = i as usize;
            let d = self.seg[h][iu / Self::B] << (63 - iu % Self::B);
            if d == 0 {
                i = (iu / Self::B) as isize - 1;
                continue;
            }
            let mut iu = iu - d.leading_zeros() as usize;
            for g in (0..h).rev() {
                iu = iu * Self::B + (63 - self.seg[g][iu].leading_zeros() as usize);
            }
            return Some(iu);
        }
        None
    }

    /// [l, r) に要素があるか。
    pub fn any(&self, l: usize, r: usize) -> bool {
        assert!(l <= r && r <= self.n);
        self.next(l).is_some_and(|x| x < r)
    }

    /// [l, r) の要素を小さい順に。
    pub fn range(&self, l: usize, r: usize) -> impl Iterator<Item = usize> + '_ {
        assert!(l <= r && r <= self.n);
        std::iter::successors(self.next(l), move |&x| self.next(x + 1)).take_while(move |&x| x < r)
    }

    /// 全要素を消す(要素数に比例)。
    pub fn clear(&mut self) {
        let xs: Vec<usize> = self.range(0, self.n).collect();
        xs.into_iter().for_each(|x| self.remove(x));
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn matches_btreeset() {
        let mut s = 31415926u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as usize
        };
        // 段数が 1〜3 になる大きさと、端数のある大きさ
        for n in [0, 1, 63, 64, 65, 4096, 4097, 300000] {
            let mut fs = FastSet::from_fn(n, |i| i % 7 == 3);
            let mut bt: BTreeSet<usize> = (0..n).filter(|i| i % 7 == 3).collect();
            for _ in 0..3000 {
                if n == 0 {
                    assert_eq!((fs.next(0), fs.prev(0)), (None, None));
                    break;
                }
                let x = next(n as u64);
                match next(4) {
                    0 => {
                        fs.insert(x);
                        bt.insert(x);
                    }
                    1 => {
                        fs.remove(x);
                        bt.remove(&x);
                    }
                    _ => {}
                }
                assert_eq!(fs.contains(x), bt.contains(&x));
                let q = next(n as u64 + 2);
                assert_eq!(fs.next(q), bt.range(q..).next().copied());
                assert_eq!(fs.prev(q), bt.range(..=q).next_back().copied());
                let (l, r) = {
                    let (a, b) = (next(n as u64 + 1), next(n as u64 + 1));
                    (a.min(b), a.max(b))
                };
                assert_eq!(fs.any(l, r), bt.range(l..r).next().is_some());
                if r - l < 500 {
                    assert!(fs.range(l, r).eq(bt.range(l..r).copied()));
                }
            }
            fs.clear();
            assert_eq!(fs.next(0), None);
        }
    }
}
