//! 移植元: https://maspypy.github.io/library/mod/modular_subset_sum.hpp
//! 参考: Faster Deterministic Modular Subset Sum (arXiv:2012.06062)

use crate::modint::modint61::ModInt61;
use crate::random::rng_64;

// region: ModularSubsetSum requires=ModInt61,Rng
// 巡回シフトができるハッシュつきセグ木。shift(k) は k の最下位ビットに応じた深さまでだけ作り直す
struct ShiftTree {
    delta: usize,
    size: usize,
    n: usize,
    dat: Vec<ModInt61>,
    base_pow: Vec<ModInt61>,
}

impl ShiftTree {
    fn new(size: usize, base: u64) -> Self {
        assert!(size.is_power_of_two());
        let n = size.trailing_zeros() as usize;
        let mut base_pow = vec![ModInt61::new(1); n];
        if n > 0 {
            base_pow[n - 1] = ModInt61::new(base);
            for i in (0..n - 1).rev() {
                base_pow[i] = base_pow[i + 1] * base_pow[i + 1];
            }
        }
        Self {
            delta: 0,
            size,
            n,
            dat: vec![ModInt61::new(0); 2 * size],
            base_pow,
        }
    }

    // 深さ k での巡回シフトのずれ(0 か 1)。値を動かさず、left / right / parent の添字計算だけでシフトを表すために使う
    #[inline]
    fn skew(&self, k: usize) -> usize {
        (self.delta >> (self.n - k)) & 1
    }

    #[inline]
    fn left(&self, k: usize, i: usize) -> usize {
        let mask = (1 << (k + 1)) - 1;
        ((2 * i + mask + 1 - self.skew(k + 1)) & mask) + (1 << (k + 1))
    }

    #[inline]
    fn right(&self, k: usize, i: usize) -> usize {
        let mask = (1 << (k + 1)) - 1;
        ((2 * i + 1 + mask + 1 - self.skew(k + 1)) & mask) + (1 << (k + 1))
    }

    #[inline]
    fn parent(&self, k: usize, i: usize) -> usize {
        let mask = (1 << k) - 1;
        (((i + self.skew(k)) & mask) + (1 << k)) / 2
    }

    #[inline]
    fn update(&mut self, k: usize, i: usize) {
        self.dat[i] = self.base_pow[k] * self.dat[self.left(k, i)] + self.dat[self.right(k, i)];
    }

    fn set(&mut self, i: usize, x: u64) {
        let mut i = (i + self.size - self.delta) % self.size + self.size;
        self.dat[i] = ModInt61::new(x);
        let mut k = self.n;
        while i != 1 {
            i = self.parent(k, i);
            k -= 1;
            self.update(k, i);
        }
    }

    fn shift(&mut self, k: usize) {
        let k = k % self.size;
        if k == 0 {
            return;
        }
        let j = k.trailing_zeros() as usize;
        self.delta = (self.delta + k) % self.size;
        for d in (0..self.n - j).rev() {
            for i in 1 << d..2 << d {
                self.update(d, i);
            }
        }
    }

    // [a, b) で t と q の値が違う位置を列挙する(違う個数に比例する時間)
    #[allow(clippy::too_many_arguments)]
    fn find_differences(
        res: &mut Vec<usize>,
        t: &Self,
        q: &Self,
        a: usize,
        b: usize,
        k: usize,
        i: usize,
        j: usize,
        x: usize,
        y: usize,
    ) {
        if t.dat[i] == q.dat[j] || a.max(x) >= b.min(y) {
            return;
        }
        if y == x + 1 {
            res.push(x);
            return;
        }
        let z = (x + y) / 2;
        Self::find_differences(res, t, q, a, b, k + 1, t.left(k, i), q.left(k, j), x, z);
        Self::find_differences(res, t, q, a, b, k + 1, t.right(k, i), q.right(k, j), z, y);
    }
}

/// 法 m での部分和問題。「選んだ数の和を m で割った余り」として作れる値を全部求め、復元もできる。
/// 作れる集合とそれを x ずらした集合の違いを、ハッシュつきセグ木で違う所だけ取り出す。$O((N + m) \log m)$。
pub struct ModularSubsetSum {
    m: usize,
    vals: Vec<usize>,
    par: Vec<Option<usize>>,
}

impl ModularSubsetSum {
    /// 0 <= vals[i] < m。
    pub fn new(m: usize, vals: &[usize]) -> Self {
        assert!(m >= 1 && vals.iter().all(|&x| x < m));
        let mut par = vec![None; m];
        let base = rng_64() % ModInt61::MOD;
        let mut k = 1;
        while (1usize << k) < 2 * m {
            k += 1;
        }
        let l = 1usize << k;
        let (mut t1, mut t2) = (ShiftTree::new(l, base), ShiftTree::new(l, base));
        t1.set(0, 1);
        t2.set(0, 1);
        t2.set(l - m, 1);
        let mut ids = vec![Vec::new(); l];
        for (i, &v) in vals.iter().enumerate() {
            ids[v].push(i);
        }
        // シフト量の差の最下位ビットが大きくなる順(ビット反転順)に処理する
        for i in 1..l {
            let x = i.reverse_bits() >> (usize::BITS as usize - k);
            if ids[x].is_empty() {
                continue;
            }
            t2.shift(x + l - t2.delta);
            for &idx in &ids[x] {
                let mut diff = Vec::new();
                ShiftTree::find_differences(&mut diff, &t1, &t2, 0, m, 0, 1, 1, 0, l);
                for d in diff {
                    if d == 0 || par[d].is_some() {
                        continue;
                    }
                    par[d] = Some(idx);
                    t1.set(d, 1);
                    t2.set((d + x) % l, 1);
                    t2.set((l + d + x - m) % l, 1);
                }
            }
        }
        Self {
            m,
            vals: vals.to_vec(),
            par,
        }
    }

    /// 余り x を作れるか。
    pub fn can(&self, x: usize) -> bool {
        x < self.m && (x == 0 || self.par[x].is_some())
    }

    /// 余り x を作る添字の集合(昇順とは限らない)。作れなければ `None`。
    pub fn restore(&self, mut x: usize) -> Option<Vec<usize>> {
        if !self.can(x) {
            return None;
        }
        let mut res = Vec::new();
        while x != 0 {
            let i = self.par[x].unwrap();
            res.push(i);
            x = (x + self.m - self.vals[i]) % self.m;
        }
        res.reverse();
        Some(res)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn brute() {
        for _ in 0..3000 {
            let m = 1 + rng(if rng(5) == 0 { 60 } else { 12 }) as usize;
            let n = rng(10) as usize;
            let vals: Vec<usize> = (0..n).map(|_| rng(m as u64) as usize).collect();
            let mut can = vec![false; m];
            can[0] = true;
            for &v in &vals {
                let prev = can.clone();
                for x in 0..m {
                    if prev[x] {
                        can[(x + v) % m] = true;
                    }
                }
            }
            let ss = ModularSubsetSum::new(m, &vals);
            for x in 0..m + 2 {
                assert_eq!(ss.can(x), x < m && can[x], "{m} {vals:?} {x}");
                match ss.restore(x) {
                    None => assert!(x >= m || !can[x]),
                    Some(ids) => {
                        let mut s = ids.clone();
                        s.sort_unstable();
                        s.dedup();
                        assert_eq!(s.len(), ids.len());
                        assert_eq!(ids.iter().map(|&i| vals[i]).sum::<usize>() % m, x);
                    }
                }
            }
        }
    }
}
