//! 移植元: https://maspypy.github.io/library/seq/cartesian_tree.hpp
//!         https://maspypy.github.io/library/seq/factorial_digit_system.hpp
//!         https://maspypy.github.io/library/seq/kth_next_permutation.hpp
//!         https://maspypy.github.io/library/seq/geometric_sequence_sum.hpp

use std::ops::{Add, Mul};

// region: CartesianTree
/// 列の最小値(`IS_MIN = false` なら最大値)を根にし、その左右を再帰的に部分木にした二分木。
/// 同じ値は添字の小さい方を上にする。スタックで線形時間。
pub struct CartesianTree<T, const IS_MIN: bool> {
    pub a: Vec<T>,
    /// range[i] = a[i] が最小(最大)であり続ける極大な区間 [l, r)。i の部分木の範囲でもある。
    pub range: Vec<(usize, usize)>,
    pub lch: Vec<Option<usize>>,
    pub rch: Vec<Option<usize>>,
    pub par: Vec<Option<usize>>,
    pub root: usize,
}

impl<T: PartialOrd + Copy, const IS_MIN: bool> CartesianTree<T, IS_MIN> {
    pub fn new(a: &[T]) -> Self {
        let n = a.len();
        assert!(n > 0);
        let is_sm = |i: usize, j: usize| {
            if IS_MIN {
                a[i] < a[j] || (a[i] == a[j] && i < j)
            } else {
                a[i] > a[j] || (a[i] == a[j] && i < j)
            }
        };
        let mut range = vec![(0, n); n];
        let (mut lch, mut rch, mut par) = (vec![None; n], vec![None; n], vec![None; n]);
        let mut st: Vec<usize> = Vec::new();
        for i in 0..n {
            while let Some(&j) = st.last() {
                if !is_sm(i, j) {
                    break;
                }
                lch[i] = Some(j);
                st.pop();
            }
            range[i].0 = st.last().map_or(0, |&j| j + 1);
            st.push(i);
        }
        st.clear();
        for i in (0..n).rev() {
            while let Some(&j) = st.last() {
                if !is_sm(i, j) {
                    break;
                }
                rch[i] = Some(j);
                st.pop();
            }
            range[i].1 = st.last().map_or(n, |&j| j);
            st.push(i);
        }
        for i in 0..n {
            for c in [lch[i], rch[i]].into_iter().flatten() {
                par[c] = Some(i);
            }
        }
        let root = (0..n).find(|&i| par[i].is_none()).unwrap();
        Self {
            a: a.to_vec(),
            range,
            lch,
            rch,
            par,
            root,
        }
    }

    /// a[i] を高さとする極大な長方形 (l, r, 高さ)。
    pub fn maximum_rectangle(&self, i: usize) -> (usize, usize, T) {
        (self.range[i].0, self.range[i].1, self.a[i])
    }
}

impl CartesianTree<i64, true> {
    /// ヒストグラムに入る最大の長方形の面積。
    pub fn max_rectangle_area(&self) -> i64 {
        (0..self.a.len())
            .map(|i| (self.range[i].1 - self.range[i].0) as i64 * self.a[i])
            .max()
            .unwrap()
            .max(0)
    }

    /// ヒストグラムに入る長方形の個数。`baseline = true` なら底辺が下端に付いたものだけ。
    pub fn count_subrectangle(&self, baseline: bool) -> i64 {
        let mut res = 0;
        for i in 0..self.a.len() {
            let (l, r, h) = self.maximum_rectangle(i);
            let x = if baseline { h } else { h * (h + 1) / 2 };
            res += x * (i - l + 1) as i64 * (r - i) as i64;
        }
        res
    }
}
// endregion

// region: FactorialDigitSystem
/// 順列を階乗進法へ: b[i] = i より右にある a[i] より小さい要素の個数。[2,0,3,1] → [2,0,1,0]。
pub fn to_factorial_digit_system(a: &[usize]) -> Vec<usize> {
    let n = a.len();
    let mut bit = vec![0u32; n + 1];
    let mut b = vec![0; n];
    for i in (0..n).rev() {
        assert!(a[i] < n);
        let mut k = a[i];
        while k > 0 {
            b[i] += bit[k] as usize;
            k &= k - 1;
        }
        let mut k = a[i] + 1;
        while k <= n {
            bit[k] += 1;
            k += k & k.wrapping_neg();
        }
    }
    b
}

/// 階乗進法から順列へ。[2,0,1,0] → [2,0,3,1]。
pub fn from_factorial_digit_system(a: &[usize]) -> Vec<usize> {
    let n = a.len();
    // 全部 1 の Fenwick 木。残っている値のうち k 番目を、木の上の二分探索で取る
    let mut bit: Vec<u32> = (0..=n).map(|k| (k & k.wrapping_neg()) as u32).collect();
    let log = (usize::BITS - n.leading_zeros()) as usize;
    let mut ans = vec![0; n];
    for i in 0..n {
        assert!(a[i] < n - i);
        let (mut pos, mut rest) = (0, a[i] as u32);
        for d in (0..log).rev() {
            let nxt = pos + (1 << d);
            if nxt <= n && bit[nxt] <= rest {
                rest -= bit[nxt];
                pos = nxt;
            }
        }
        ans[i] = pos;
        let mut k = pos + 1;
        while k <= n {
            bit[k] -= 1;
            k += k & k.wrapping_neg();
        }
    }
    ans
}
// endregion

// region: KthNextPermutation
/// p を辞書順で k 個先の並びに書き換え、変わった末尾の項数を返す。k 個先がなければ `None`(p はそのまま)。
/// p の要素は相異なること。https://codeforces.com/contest/1443/problem/E
pub fn kth_next_permutation<T: Ord + Copy>(p: &mut [T], k: usize) -> Option<usize> {
    let mut k = k as u64;
    // 末尾から順に、階乗進法の桁へ k を繰り上げていく。s は見た末尾の要素(昇順)
    let mut rk: Vec<usize> = Vec::new();
    let mut s: Vec<T> = Vec::new();
    let mut i = p.len();
    while k > 0 && i > 0 {
        let n = rk.len() as u64 + 1;
        let now = s.partition_point(|&x| x < p[i - 1]);
        k += now as u64;
        rk.push((k % n) as usize);
        k /= n;
        s.insert(now, p[i - 1]);
        i -= 1;
    }
    if k > 0 {
        return None;
    }
    let res = rk.len();
    while let Some(r) = rk.pop() {
        p[i] = s.remove(r);
        i += 1;
    }
    Some(res)
}
// endregion

// region: GeometricSequenceSum
/// 1 + r + ... + r^(n-1)。割り算を使わない(r = 1 や、逆元のない法でもよい)。`one` は乗法の単位元。
pub fn geometric_sequence_sum<T: Copy + Default + Add<Output = T> + Mul<Output = T>>(r: T, n: usize, one: T) -> T {
    let n = n as u64;
    if n == 0 {
        return T::default();
    }
    // (r^m, 1 + ... + r^(m-1)) を、m を n の上位ビットから伸ばして作る
    let (mut x, mut y) = (r, one);
    for b in (0..n.ilog2()).rev() {
        (x, y) = (x * x, x * y + y);
        if n & (1 << b) != 0 {
            (x, y) = (x * r, y + x);
        }
    }
    y
}

/// k = 0..K1 について Σ_{i=0}^{n-1} i^k r^i。`one` は乗法の単位元。
pub fn geometric_sequence_sum_k<T, const K1: usize>(r: T, n: usize, one: T) -> [T; K1]
where
    T: Copy + Default + Add<Output = T> + Mul<Output = T>,
{
    let mut n = n as u64;
    let zero = T::default();
    let mut comb = [[zero; K1]; K1];
    if K1 > 0 {
        comb[0][0] = one;
    }
    for i in 0..K1.saturating_sub(1) {
        for j in 0..=i {
            comb[i + 1][j] = comb[i + 1][j] + comb[i][j];
            comb[i + 1][j + 1] = comb[i + 1][j + 1] + comb[i][j];
        }
    }
    // (長さ, r^長さ, Σ i^k r^i)。2つの区間をつなぐと、後ろの i が前の長さだけずれる
    let mul = |l: &(T, T, [T; K1]), rr: &(T, T, [T; K1])| {
        let mut c = [zero; K1];
        for k in 0..K1 {
            c[k] = l.2[k];
            let mut coef = l.1;
            for j in 0..=k {
                c[k] = c[k] + comb[k][j] * coef * rr.2[k - j];
                coef = coef * l.0;
            }
        }
        (l.0 + rr.0, l.1 * rr.1, c)
    };
    let mut res = (zero, one, [zero; K1]);
    let mut a = (one, r, [zero; K1]);
    if K1 > 0 {
        a.2[0] = one;
    }
    while n > 0 {
        if n & 1 == 1 {
            res = mul(&res, &a);
        }
        a = mul(&a, &a);
        n /= 2;
    }
    res.2
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn run_cartesian<const IS_MIN: bool>() {
        for _ in 0..500 {
            let n = 1 + rng(25) as usize;
            let a: Vec<i64> = (0..n).map(|_| rng(6) as i64).collect();
            let ct = CartesianTree::<i64, IS_MIN>::new(&a);
            let key = |i: usize| (if IS_MIN { a[i] } else { -a[i] }, i);
            let best = |l: usize, r: usize| (l..r).min_by_key(|&i| key(i));
            assert_eq!(Some(ct.root), best(0, n));
            for i in 0..n {
                let (mut l, mut r) = (i, i + 1);
                while l > 0 && key(l - 1) > key(i) {
                    l -= 1;
                }
                while r < n && key(r) > key(i) {
                    r += 1;
                }
                assert_eq!(ct.range[i], (l, r));
                assert_eq!(ct.lch[i], best(l, i));
                assert_eq!(ct.rch[i], best(i + 1, r));
                for c in [ct.lch[i], ct.rch[i]].into_iter().flatten() {
                    assert_eq!(ct.par[c], Some(i));
                }
            }
            if IS_MIN {
                let ct = CartesianTree::<i64, true>::new(&a);
                let (mut area, mut cnt, mut base) = (0, 0, 0);
                for l in 0..n {
                    for r in l + 1..=n {
                        let h = *a[l..r].iter().min().unwrap();
                        area = area.max(h * (r - l) as i64);
                        base += h;
                        cnt += h * (h + 1) / 2;
                    }
                }
                assert_eq!(ct.max_rectangle_area(), area);
                assert_eq!(ct.count_subrectangle(true), base);
                assert_eq!(ct.count_subrectangle(false), cnt);
            }
        }
    }

    #[test]
    fn cartesian() {
        run_cartesian::<true>();
        run_cartesian::<false>();
    }

    fn next_perm(p: &mut [usize]) -> bool {
        let n = p.len();
        let Some(i) = (0..n.saturating_sub(1)).rev().find(|&i| p[i] < p[i + 1]) else {
            return false;
        };
        let j = (i + 1..n).rev().find(|&j| p[j] > p[i]).unwrap();
        p.swap(i, j);
        p[i + 1..].reverse();
        true
    }

    #[test]
    fn permutations() {
        assert_eq!(to_factorial_digit_system(&[2, 0, 3, 1]), vec![2, 0, 1, 0]);
        for n in 0..7usize {
            let mut p: Vec<usize> = (0..n).collect();
            let mut all = vec![p.clone()];
            while next_perm(&mut p) {
                all.push(p.clone());
            }
            for (idx, p) in all.iter().enumerate() {
                let d = to_factorial_digit_system(p);
                for i in 0..n {
                    assert_eq!(d[i], (i + 1..n).filter(|&j| p[j] < p[i]).count());
                }
                assert_eq!(&from_factorial_digit_system(&d), p);
                for k in [0, 1, 2, 5, rng(800), rng(800)] {
                    // 値を飛び飛びにしても動く
                    let mut q: Vec<usize> = p.iter().map(|&v| v * 3 + 1).collect();
                    let got = kth_next_permutation(&mut q, k as usize);
                    match all.get(idx + k as usize) {
                        None => {
                            assert_eq!(got, None);
                            assert_eq!(q, p.iter().map(|&v| v * 3 + 1).collect::<Vec<_>>());
                        }
                        Some(w) => {
                            assert_eq!(q, w.iter().map(|&v| v * 3 + 1).collect::<Vec<_>>());
                            let changed = (0..n).find(|&i| w[i] != p[i]).map_or(0, |i| n - i);
                            assert!(got.unwrap() >= changed);
                        }
                    }
                }
            }
        }
        let mut big: Vec<u32> = (0..100_000).collect();
        assert_eq!(
            kth_next_permutation(&mut big, 1_000_000_000_000_000_000u64 as usize).map(|c| c <= 21),
            Some(true)
        );
    }

    #[test]
    fn geometric() {
        const M: u64 = 1_000_000_007;
        #[derive(Clone, Copy, Default, PartialEq, Debug)]
        struct Z(u64);
        impl Add for Z {
            type Output = Z;
            fn add(self, o: Z) -> Z {
                Z((self.0 + o.0) % M)
            }
        }
        impl Mul for Z {
            type Output = Z;
            fn mul(self, o: Z) -> Z {
                Z(self.0 * o.0 % M)
            }
        }
        for _ in 0..300 {
            let r = Z(rng(5) * rng(M) % M + rng(2));
            let n = rng(40);
            let mut want = [Z(0); 4];
            let mut pw = Z(1);
            for i in 0..n {
                let mut ik = Z(1);
                for k in 0..4 {
                    want[k] = want[k] + ik * pw;
                    ik = ik * Z(i);
                }
                pw = pw * r;
            }
            assert_eq!(geometric_sequence_sum(r, n as usize, Z(1)), want[0]);
            assert_eq!(geometric_sequence_sum_k::<Z, 4>(r, n as usize, Z(1)), want);
        }
        assert_eq!(geometric_sequence_sum(2i64, 10, 1), 1023);
        assert_eq!(geometric_sequence_sum_k::<i64, 2>(2, 4, 1), [15, 2 + 2 * 4 + 3 * 8]);
    }
}
