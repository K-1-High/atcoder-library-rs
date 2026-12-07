//! 移植元: https://maspypy.github.io/library/ds/fenwicktree/fenwicktree.hpp
//!         https://maspypy.github.io/library/ds/segtree/segtree.hpp
//! ACL の FenwickTree / Segtree に無い機能(二分探索、xor をかけた区間積、まとめての更新)を持つ版。

use crate::alg::group::Group;
use ac_library::Monoid;

// region: GroupFenwickTree requires=Group
/// 可換群の Fenwick 木。1 点更新・区間積に加えて、木の上の二分探索(`max_right` / `min_left` / `kth`)ができる。
pub struct GroupFenwickTree<G: Group> {
    n: usize,
    dat: Vec<G::S>,
    total: G::S,
}

impl<G: Group> GroupFenwickTree<G> {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            dat: vec![G::identity(); n],
            total: G::identity(),
        }
    }

    /// `f(i)` を初期値にして O(n) で作る。
    pub fn from_fn(n: usize, f: impl FnMut(usize) -> G::S) -> Self {
        let mut dat: Vec<G::S> = (0..n).map(f).collect();
        for i in 1..=n {
            let j = i + (i & i.wrapping_neg());
            if j <= n {
                dat[j - 1] = G::binary_operation(&dat[i - 1], &dat[j - 1]);
            }
        }
        let mut res = Self {
            n,
            dat,
            total: G::identity(),
        };
        res.total = res.prefix_prod(n);
        res
    }

    pub fn prod_all(&self) -> G::S {
        self.total.clone()
    }

    /// `[0, k)` の積。
    pub fn prefix_prod(&self, k: usize) -> G::S {
        let mut k = k.min(self.n);
        let mut ret = G::identity();
        while k > 0 {
            ret = G::binary_operation(&ret, &self.dat[k - 1]);
            k -= k & k.wrapping_neg();
        }
        ret
    }

    /// `[l, r)` の積。
    pub fn prod(&self, mut l: usize, r: usize) -> G::S {
        let mut r = r.min(self.n);
        assert!(l <= r);
        // r と l を交互に下位ビットから落としていくと、共通の接頭辞に着いたところで両者が一致する。
        // 手前の loop は [0, r) 側、後ろは [0, l) 側の積を集め、後者は逆元で引く
        let (mut pos, mut neg) = (G::identity(), G::identity());
        while l < r {
            pos = G::binary_operation(&pos, &self.dat[r - 1]);
            r -= r & r.wrapping_neg();
        }
        while r < l {
            neg = G::binary_operation(&neg, &self.dat[l - 1]);
            l -= l & l.wrapping_neg();
        }
        G::binary_operation(&pos, &G::inverse(&neg))
    }

    pub fn get_all(&self) -> Vec<G::S> {
        (0..self.n).map(|i| self.prod(i, i + 1)).collect()
    }

    /// a[k] に x を掛ける(足す)。
    pub fn multiply(&mut self, k: usize, x: G::S) {
        self.total = G::binary_operation(&self.total, &x);
        let mut k = k + 1;
        while k <= self.n {
            self.dat[k - 1] = G::binary_operation(&self.dat[k - 1], &x);
            k += k & k.wrapping_neg();
        }
    }

    /// a[k] を x に置き換える。
    pub fn set(&mut self, k: usize, x: G::S) {
        let diff = G::binary_operation(&G::inverse(&self.prod(k, k + 1)), &x);
        self.multiply(k, diff);
    }

    /// `check(a[l..r) の積)` が成り立つ最大の r。`check` は r について単調で、単位元では成り立つこと。O(log n)。
    pub fn max_right(&self, check: impl Fn(&G::S) -> bool, l: usize) -> usize {
        self.max_right_with_index(|_, x| check(x), l)
    }

    /// `check(r, a[l..r) の積)` を使う版。
    pub fn max_right_with_index(&self, check: impl Fn(usize, &G::S) -> bool, l: usize) -> usize {
        assert!(check(l, &G::identity()));
        let n = self.n;
        let mut s = G::identity();
        let mut i = l;
        // s は a[l..i) の積の代わりに「a[0..i) から a[0..l) を除いたもの」を持つ。まず 2^k 進めない高さ k を探す
        let mut k = loop {
            if i % 2 == 1 {
                s = G::binary_operation(&s, &G::inverse(&self.dat[i - 1]));
                i -= 1;
            }
            if i == 0 {
                break (usize::BITS - n.leading_zeros()) as usize;
            }
            let k = i.trailing_zeros() as usize - 1;
            if i + (1 << k) > n {
                break k;
            }
            let t = G::binary_operation(&s, &self.dat[i + (1 << k) - 1]);
            if !check(i + (1 << k), &t) {
                break k;
            }
            s = G::binary_operation(&s, &G::inverse(&self.dat[i - 1]));
            i -= i & i.wrapping_neg();
        };
        while k > 0 {
            k -= 1;
            if i + (1 << k) - 1 < n {
                let t = G::binary_operation(&s, &self.dat[i + (1 << k) - 1]);
                if i + (1 << k) <= l || check(i + (1 << k), &t) {
                    i += 1 << k;
                    s = t;
                }
            }
        }
        i
    }

    /// `check(a[l..r) の積)` が成り立つ最小の l。O(log n)。
    pub fn min_left(&self, check: impl Fn(&G::S) -> bool, r: usize) -> usize {
        assert!(check(&G::identity()));
        let mut s = G::identity();
        let mut i = r;
        let mut k = 0;
        while i > 0 && check(&s) {
            s = G::binary_operation(&s, &self.dat[i - 1]);
            k = i.trailing_zeros() as usize;
            i -= i & i.wrapping_neg();
        }
        if check(&s) {
            return 0;
        }
        // check が成り立たないままで、できるだけ右へ戻す
        while k > 0 {
            k -= 1;
            let t = G::binary_operation(&s, &G::inverse(&self.dat[i + (1 << k) - 1]));
            if !check(&t) {
                i += 1 << k;
                s = t;
            }
        }
        i + 1
    }

    /// `a[l..r) の和 <= k` となる最大の r(0 始まりで k 番目の要素の位置。値は 0 以上であること)。
    pub fn kth(&self, k: G::S, l: usize) -> usize
    where
        G::S: PartialOrd,
    {
        self.max_right(|x| *x <= k, l)
    }
}
// endregion

// region: SegtreeXorProd
/// 可換モノイドのセグメント木。添字に xor をかけた区間積と、近い位置をまとめて更新する操作を持つ。
/// 普通の `set` / `prod` / `max_right` だけなら ACL の `Segtree` を使う。
pub struct SegtreeXorProd<M: Monoid> {
    n: usize,
    log: usize,
    size: usize,
    dat: Vec<M::S>,
}

impl<M: Monoid> SegtreeXorProd<M> {
    pub fn new(v: &[M::S]) -> Self {
        let n = v.len();
        let size = n.next_power_of_two();
        let mut dat = vec![M::identity(); 2 * size];
        dat[size..size + n].clone_from_slice(v);
        for i in (1..size).rev() {
            dat[i] = M::binary_operation(&dat[2 * i], &dat[2 * i + 1]);
        }
        Self {
            n,
            log: size.trailing_zeros() as usize,
            size,
            dat,
        }
    }

    pub fn get(&self, i: usize) -> M::S {
        self.dat[self.size + i].clone()
    }

    pub fn set(&mut self, i: usize, x: M::S) {
        let mut i = i + self.size;
        self.dat[i] = x;
        while i > 1 {
            i /= 2;
            self.dat[i] = M::binary_operation(&self.dat[2 * i], &self.dat[2 * i + 1]);
        }
    }

    pub fn prod(&self, l: usize, r: usize) -> M::S {
        self.xor_prod(l, r, 0)
    }

    /// i が `[l, r)` を動くときの a[i xor x] の積。`x` と `r` は 2 冪に切り上げた長さ以下。O(log n)。
    pub fn xor_prod(&self, mut l: usize, mut r: usize, mut x: usize) -> M::S {
        let mut res = M::identity();
        for k in 0..=self.log {
            if l >= r {
                break;
            }
            if l & 1 == 1 {
                res = M::binary_operation(&res, &self.dat[(self.size >> k) + (l ^ x)]);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                res = M::binary_operation(&res, &self.dat[(self.size >> k) + (r ^ x)]);
            }
            l /= 2;
            r /= 2;
            x /= 2;
        }
        res
    }

    /// 昇順に並んだ位置 `idx` の値を `f(i)` に置き換える。親の計算を共有するので、近い位置が多いほど速い。
    pub fn set_many_sorted(&mut self, idx: &[usize], mut f: impl FnMut(usize) -> M::S) {
        if idx.is_empty() {
            return;
        }
        assert!(idx.windows(2).all(|w| w[0] < w[1]) && idx[idx.len() - 1] < self.n);
        let mut cur: Vec<usize> = idx.iter().map(|&i| i + self.size).collect();
        for (k, &i) in idx.iter().enumerate() {
            self.dat[cur[k]] = f(i);
        }
        while cur[0] > 1 {
            let mut nxt = 0;
            for k in 0..cur.len() {
                let p = cur[k] >> 1;
                if nxt > 0 && cur[nxt - 1] == p {
                    continue;
                }
                self.dat[p] = M::binary_operation(&self.dat[2 * p], &self.dat[2 * p + 1]);
                cur[nxt] = p;
                nxt += 1;
            }
            cur.truncate(nxt);
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Additive, Max};

    #[test]
    fn group_fenwick_matches_naive() {
        for _ in 0..2000 {
            let n = rng(40) as usize;
            let mut a: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let mut bit = if rng(2) == 0 {
                GroupFenwickTree::<Additive<i64>>::from_fn(n, |i| a[i])
            } else {
                let mut b = GroupFenwickTree::<Additive<i64>>::new(n);
                for i in 0..n {
                    b.multiply(i, a[i]);
                }
                b
            };
            for _ in 0..40 {
                let l = rng(n as u64 + 1) as usize;
                let r = l + rng((n - l) as u64 + 1) as usize;
                assert_eq!(bit.prod(l, r), a[l..r].iter().sum::<i64>());
                assert_eq!(bit.prefix_prod(r), a[..r].iter().sum::<i64>());
                assert_eq!(bit.prod_all(), a.iter().sum::<i64>());
                let lim = rng(60) as i64;
                let want = (l..=n).rev().find(|&x| a[l..x].iter().sum::<i64>() <= lim).unwrap();
                assert_eq!(bit.max_right(|&s| s <= lim, l), want, "{a:?} {l} {lim}");
                assert_eq!(bit.kth(lim, l), want);
                let want_idx = (l..=n)
                    .rev()
                    .find(|&x| (l..=x).all(|y| a[l..y].iter().sum::<i64>() + y as i64 <= lim + l as i64))
                    .unwrap();
                assert_eq!(
                    bit.max_right_with_index(|i, &s| s + i as i64 <= lim + l as i64, l),
                    want_idx
                );
                let want_l = (0..=r).find(|&x| a[x..r].iter().sum::<i64>() <= lim).unwrap();
                assert_eq!(bit.min_left(|&s| s <= lim, r), want_l, "{a:?} {r} {lim}");
                if n > 0 {
                    let (i, x) = (rng(n as u64) as usize, rng(10) as i64);
                    if rng(2) == 0 {
                        bit.set(i, x);
                        a[i] = x;
                    } else {
                        bit.multiply(i, x);
                        a[i] += x;
                    }
                }
            }
            assert_eq!(bit.get_all(), a);
        }
    }

    #[test]
    fn xor_prod_matches_naive() {
        for _ in 0..2000 {
            let n = 1 << rng(6);
            let mut a: Vec<i64> = (0..n).map(|_| rng(100) as i64).collect();
            let mut seg = SegtreeXorProd::<Max<i64>>::new(&a);
            for _ in 0..30 {
                let l = rng(n as u64 + 1) as usize;
                let r = l + rng((n - l) as u64 + 1) as usize;
                let x = rng(n as u64) as usize;
                assert_eq!(
                    seg.xor_prod(l, r, x),
                    (l..r).map(|i| a[i ^ x]).max().unwrap_or(i64::MIN)
                );
                assert_eq!(seg.prod(l, r), a[l..r].iter().copied().max().unwrap_or(i64::MIN));
                if rng(2) == 0 {
                    let (i, v) = (rng(n as u64) as usize, rng(100) as i64);
                    seg.set(i, v);
                    a[i] = v;
                } else {
                    let idx: Vec<usize> = (0..n).filter(|_| rng(3) == 0).collect();
                    for &i in &idx {
                        a[i] = rng(100) as i64;
                    }
                    seg.set_many_sorted(&idx, |i| a[i]);
                }
                assert_eq!((0..n).map(|i| seg.get(i)).collect::<Vec<_>>(), a);
            }
        }
        // 長さが 2 冪でないとき
        let a = [3i64, 1, 4, 1, 5];
        let seg = SegtreeXorProd::<Max<i64>>::new(&a);
        assert_eq!(seg.prod(1, 4), 4);
        assert_eq!(seg.xor_prod(0, 2, 4), 5);
    }
}
