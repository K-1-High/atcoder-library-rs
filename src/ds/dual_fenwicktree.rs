//! 移植元: https://maspypy.github.io/library/ds/fenwicktree/dual_fenwicktree.hpp

use crate::alg::group::Group;

// region: DualFenwickTree requires=Group
/// 区間 [l, r) に x を掛け(足し)、1点の値を取る Fenwick 木。可換群(和・xor など)。
/// 双対セグ木より軽いが、逆元が要る(代入や chmin には使えない)。
pub struct DualFenwickTree<G: Group> {
    dat: Vec<G::S>,
}

impl<G: Group> DualFenwickTree<G> {
    /// 全点が単位元。
    pub fn new(n: usize) -> Self {
        DualFenwickTree {
            dat: vec![G::identity(); n],
        }
    }

    pub fn len(&self) -> usize {
        self.dat.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dat.is_empty()
    }

    /// k 番目の値。
    pub fn get(&self, k: usize) -> G::S {
        let (n, mut k) = (self.len(), k + 1);
        let mut x = G::identity();
        while k <= n {
            x = G::binary_operation(&x, &self.dat[k - 1]);
            k += k & k.wrapping_neg();
        }
        x
    }

    /// 全点の値を O(n) で。
    pub fn get_all(&self) -> Vec<G::S> {
        let mut a = self.dat.clone();
        let n = a.len();
        for i in (1..=n).rev() {
            let j = i + (i & i.wrapping_neg());
            if j <= n {
                a[i - 1] = G::binary_operation(&a[i - 1], &a[j - 1]);
            }
        }
        a
    }

    /// [l, r) の各点に x を掛ける。
    pub fn apply(&mut self, l: usize, r: usize, x: G::S) {
        assert!(l <= r && r <= self.len());
        let neg = G::inverse(&x);
        // [0, r) に x、[0, l) に x の逆元を掛けた差が [l, r)。両方が通る節点は打ち消し合うので、
        // r を下げて l 以下になったら止め、残りの l 側だけに逆元を掛ける
        let (mut l, mut r) = (l, r);
        while l < r {
            self.dat[r - 1] = G::binary_operation(&x, &self.dat[r - 1]);
            r -= r & r.wrapping_neg();
        }
        while r < l {
            self.dat[l - 1] = G::binary_operation(&neg, &self.dat[l - 1]);
            l -= l & l.wrapping_neg();
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Additive;

    #[test]
    fn matches_naive() {
        let mut s = 11111u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        for n in [1usize, 2, 9, 50] {
            let mut f: DualFenwickTree<Additive<i64>> = DualFenwickTree::new(n);
            let mut naive = vec![0i64; n];
            for _ in 0..1000 {
                let (a, b) = (next(n as u64 + 1) as usize, next(n as u64 + 1) as usize);
                let (l, r) = (a.min(b), a.max(b));
                let x = next(21) as i64 - 10;
                f.apply(l, r, x);
                naive[l..r].iter_mut().for_each(|v| *v += x);
                let k = next(n as u64) as usize;
                assert_eq!(f.get(k), naive[k]);
            }
            assert_eq!(f.get_all(), naive);
        }
    }
}
