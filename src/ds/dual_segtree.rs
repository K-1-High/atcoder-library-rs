//! 移植元: https://maspypy.github.io/library/ds/segtree/dual_segtree.hpp

use ac_library::Monoid;

// region: DualSegtree
/// 双対セグ木: 区間に作用 `a` を掛け(`apply`)、1点の値を取る(`get`)。
/// 各点の値は「初期値のあとに、かかった作用を古い順に `M` で掛けたもの」。
/// 区間の積は取れない代わりに、遅延セグ木より軽く、値と作用を別に考えなくてよい。
/// ACL の `Monoid` には可換かどうかの情報が無いので、C++ が可換なら省く push を常に行う。
pub struct DualSegtree<M: Monoid> {
    n: usize,
    log: u32,
    size: usize,
    laz: Vec<M::S>,
    has_laz: Vec<bool>,
}

impl<M: Monoid> From<Vec<M::S>> for DualSegtree<M> {
    fn from(v: Vec<M::S>) -> Self {
        let n = v.len();
        let log = n.next_power_of_two().trailing_zeros();
        let size = 1 << log;
        let mut laz = vec![M::identity(); size * 2];
        for (i, x) in v.into_iter().enumerate() {
            laz[size + i] = x;
        }
        DualSegtree {
            n,
            log,
            size,
            laz,
            has_laz: vec![false; size],
        }
    }
}

impl<M: Monoid> DualSegtree<M> {
    /// 全点が単位元。
    pub fn new(n: usize) -> Self {
        vec![M::identity(); n].into()
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn get(&mut self, p: usize) -> M::S {
        assert!(p < self.n);
        let p = p + self.size;
        for i in (1..=self.log).rev() {
            self.push(p >> i);
        }
        self.laz[p].clone()
    }

    pub fn get_all(&mut self) -> Vec<M::S> {
        for k in 1..self.size {
            self.push(k);
        }
        self.laz[self.size..self.size + self.n].to_vec()
    }

    /// p の値を x に置き換える(それまでにかかった作用も消える)。
    pub fn set(&mut self, p: usize, x: M::S) {
        self.get(p);
        self.laz[p + self.size] = x;
    }

    /// [l, r) の各点 v を `v * a` にする。
    pub fn apply(&mut self, l: usize, r: usize, a: M::S) {
        assert!(l <= r && r <= self.n);
        if l == r {
            return;
        }
        let (mut l, mut r) = (l + self.size, r + self.size);
        // 非可換なら、これから掛ける節点より上に溜まった古い作用を先に下ろす
        for i in (1..=self.log).rev() {
            if (l >> i) << i != l {
                self.push(l >> i);
            }
            if (r >> i) << i != r {
                self.push((r - 1) >> i);
            }
        }
        while l < r {
            if l & 1 == 1 {
                self.all_apply(l, &a);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                self.all_apply(r, &a);
            }
            l >>= 1;
            r >>= 1;
        }
    }

    fn push(&mut self, k: usize) {
        if !self.has_laz[k] {
            return;
        }
        self.has_laz[k] = false;
        let a = std::mem::replace(&mut self.laz[k], M::identity());
        self.all_apply(2 * k, &a);
        self.all_apply(2 * k + 1, &a);
    }

    fn all_apply(&mut self, k: usize, a: &M::S) {
        self.laz[k] = M::binary_operation(&self.laz[k], a);
        if k < self.size {
            self.has_laz[k] = true;
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::monoid::Affine;
    use ac_library::ModInt998244353 as Mint;

    type A = Affine<Mint>;

    #[test]
    fn matches_naive_noncommutative() {
        let mut s = 13131u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        for n in [1usize, 2, 7, 33] {
            let init: Vec<(Mint, Mint)> = (0..n).map(|_| (Mint::new(next(5) + 1), Mint::new(next(5)))).collect();
            let mut seg: DualSegtree<A> = init.clone().into();
            let mut naive = init;
            for _ in 0..2000 {
                let (a, b) = (next(n as u64 + 1) as usize, next(n as u64 + 1) as usize);
                let (l, r) = (a.min(b), a.max(b));
                let f = (Mint::new(next(5) + 1), Mint::new(next(5)));
                match next(5) {
                    0 => {
                        let p = next(n as u64) as usize;
                        seg.set(p, f);
                        naive[p] = f;
                    }
                    _ => {
                        seg.apply(l, r, f);
                        naive[l..r].iter_mut().for_each(|v| *v = A::binary_operation(v, &f));
                    }
                }
                let p = next(n as u64) as usize;
                assert_eq!(seg.get(p), naive[p]);
            }
            assert_eq!(seg.get_all(), naive);
        }
    }
}
