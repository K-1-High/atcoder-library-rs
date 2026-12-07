//! 移植元: https://maspypy.github.io/library/setfunc/bitwise_transform.hpp ほか
//! (zeta, hadamard, xor_convolution, and_convolution, or_convolution, ranked_zeta, subset_convolution)

use std::ops::{Add, Mul, Sub};

// region: BitwiseTransform
/// 長さ 2^n の列に、各ビットについて「そのビットが 0 の要素 lo と 1 の要素 hi」の組へ `f(lo, hi)` を当てる。
/// ビットごとに全体をなめる代わりに半分ずつ再帰するので、小さい塊がキャッシュに乗ったまま処理される。
fn bitwise_transform<T>(a: &mut [T], f: &impl Fn(&mut T, &mut T)) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    let (lo, hi) = a.split_at_mut(n / 2);
    bitwise_transform(lo, f);
    bitwise_transform(hi, f);
    lo.iter_mut().zip(hi.iter_mut()).for_each(|(x, y)| f(x, y));
}

fn check_len(n: usize) {
    assert!(n >= 1 && n.is_power_of_two());
}

/// a[s] ← Σ_{t ⊇ s} a[t]
pub fn superset_zeta<T: Copy + Add<Output = T>>(a: &mut [T]) {
    check_len(a.len());
    bitwise_transform(a, &|x, y| *x = *x + *y);
}

/// `superset_zeta` の逆変換。
pub fn superset_mobius<T: Copy + Sub<Output = T>>(a: &mut [T]) {
    check_len(a.len());
    bitwise_transform(a, &|x, y| *x = *x - *y);
}

/// a[s] ← Σ_{t ⊆ s} a[t]
pub fn subset_zeta<T: Copy + Add<Output = T>>(a: &mut [T]) {
    check_len(a.len());
    bitwise_transform(a, &|x, y| *y = *y + *x);
}

/// `subset_zeta` の逆変換。
pub fn subset_mobius<T: Copy + Sub<Output = T>>(a: &mut [T]) {
    check_len(a.len());
    bitwise_transform(a, &|x, y| *y = *y - *x);
}

/// b[j] = Σ_i (-1)^{popcount(i & j)} a[i]。2回当てると全体が 2^n 倍になる(割ってはいない)。
pub fn hadamard<T: Copy + Add<Output = T> + Sub<Output = T>>(a: &mut [T]) {
    check_len(a.len());
    bitwise_transform(a, &|x, y| (*x, *y) = (*x + *y, *x - *y));
}

/// c[k] = Σ_{i ^ j = k} a[i] b[j]。`inv_len` は 1 / (列の長さ) を表す値(mod なら逆元)。
pub fn xor_convolution<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>>(
    a: &[T],
    b: &[T],
    inv_len: T,
) -> Vec<T> {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    hadamard(&mut a);
    hadamard(&mut b);
    a.iter_mut().zip(&b).for_each(|(x, &y)| *x = *x * y);
    hadamard(&mut a);
    a.iter_mut().for_each(|x| *x = *x * inv_len);
    a
}

/// c[k] = Σ_{i & j = k} a[i] b[j]
pub fn and_convolution<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>>(a: &[T], b: &[T]) -> Vec<T> {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    superset_zeta(&mut a);
    superset_zeta(&mut b);
    a.iter_mut().zip(&b).for_each(|(x, &y)| *x = *x * y);
    superset_mobius(&mut a);
    a
}

/// c[k] = Σ_{i | j = k} a[i] b[j]
pub fn or_convolution<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>>(a: &[T], b: &[T]) -> Vec<T> {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    subset_zeta(&mut a);
    subset_zeta(&mut b);
    a.iter_mut().zip(&b).for_each(|(x, &y)| *x = *x * y);
    subset_mobius(&mut a);
    a
}

/// 各集合 s の値を「大きさ popcount(s) の欄」に置いてから、欄ごとに部分集合のゼータ変換をする。
/// K は n + 1 以上(n は台集合の大きさ)。
pub fn ranked_zeta<T: Copy + Default + Add<Output = T>, const K: usize>(f: &[T]) -> Vec<[T; K]> {
    check_len(f.len());
    assert!(f.len().trailing_zeros() < K as u32);
    let mut r = vec![[T::default(); K]; f.len()];
    for (s, &x) in f.iter().enumerate() {
        r[s][s.count_ones() as usize] = x;
    }
    bitwise_transform(&mut r, &|x: &mut [T; K], y: &mut [T; K]| {
        for d in 0..K {
            y[d] = y[d] + x[d];
        }
    });
    r
}

pub fn ranked_mobius<T: Copy + Sub<Output = T>, const K: usize>(mut r: Vec<[T; K]>) -> Vec<T> {
    bitwise_transform(&mut r, &|x: &mut [T; K], y: &mut [T; K]| {
        for d in 0..K {
            y[d] = y[d] - x[d];
        }
    });
    r.iter().enumerate().map(|(s, v)| v[s.count_ones() as usize]).collect()
}

/// c[s] = Σ_{t ⊆ s} a[t] b[s \ t](交わらない和集合での畳み込み)。O(n^2 2^n)。K は n + 1 以上。
pub fn subset_convolution<T, const K: usize>(a: &[T], b: &[T]) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let mut ra = ranked_zeta::<T, K>(a);
    let rb = ranked_zeta::<T, K>(b);
    let n = a.len().trailing_zeros() as usize;
    for (f, g) in ra.iter_mut().zip(&rb) {
        // 大きさの欄どうしを多項式として掛ける(上の欄から、その場で)
        for d in (0..=n).rev() {
            let mut x = T::default();
            for i in 0..=d {
                x = x + f[i] * g[d - i];
            }
            f[d] = x;
        }
    }
    ranked_mobius(ra)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::ModInt998244353 as Mint;

    #[test]
    fn naive() {
        for n in 0..7 {
            let len = 1usize << n;
            let a: Vec<Mint> = (0..len).map(|_| Mint::new(rng(998244353))).collect();
            let b: Vec<Mint> = (0..len).map(|_| Mint::new(rng(998244353))).collect();
            let mut z = a.clone();
            subset_zeta(&mut z);
            for s in 0..len {
                assert_eq!(z[s], (0..len).filter(|t| t & s == *t).map(|t| a[t]).sum::<Mint>());
            }
            subset_mobius(&mut z);
            assert_eq!(z, a);
            superset_zeta(&mut z);
            for s in 0..len {
                assert_eq!(z[s], (0..len).filter(|t| t & s == s).map(|t| a[t]).sum::<Mint>());
            }
            superset_mobius(&mut z);
            assert_eq!(z, a);
            let conv = |op: &dyn Fn(usize, usize) -> Option<usize>| {
                let mut c = vec![Mint::new(0); len];
                for i in 0..len {
                    for j in 0..len {
                        if let Some(k) = op(i, j) {
                            c[k] += a[i] * b[j];
                        }
                    }
                }
                c
            };
            assert_eq!(xor_convolution(&a, &b, Mint::new(len).inv()), conv(&|i, j| Some(i ^ j)));
            assert_eq!(and_convolution(&a, &b), conv(&|i, j| Some(i & j)));
            assert_eq!(or_convolution(&a, &b), conv(&|i, j| Some(i | j)));
            assert_eq!(
                subset_convolution::<Mint, 8>(&a, &b),
                conv(&|i, j| (i & j == 0).then_some(i | j))
            );
        }
        // 整数でも使える
        let mut v = vec![1i64, 2, 3, 4];
        hadamard(&mut v);
        assert_eq!(v, vec![10, -2, -4, 0]);
    }
}
