//! 移植元: https://maspypy.github.io/library/setfunc/online/online_subset_zeta.hpp
//!         https://maspypy.github.io/library/setfunc/online/online_subset_mobius.hpp
//!         https://maspypy.github.io/library/setfunc/online/online_or_convolution.hpp
//!         https://maspypy.github.io/library/setfunc/division_free_xor_convolution.hpp
//!         https://maspypy.github.io/library/setfunc/boolean_range_add_point_get.hpp

use crate::alg::group::Group;
use crate::random::rng;
use std::ops::{Add, Mul, Sub};

// region: OnlineSubsetZeta
/// a[0], a[1], ... を添字の順に1つずつ受け取り、そのたびに ζ(a)[i] = Σ_{j ⊆ i} a[j] を返す。
/// 添字をセグ木の葉と見て、全部の値が出そろった部分木はゼータ変換済みにしておく。
pub struct OnlineSubsetZeta<T> {
    p: usize,
    a: Vec<T>,
}

impl<T: Copy + Default + Add<Output = T>> OnlineSubsetZeta<T> {
    pub fn new(log: usize) -> Self {
        Self {
            p: 0,
            a: vec![T::default(); 1 << log],
        }
    }

    /// a[i] を決め、ζ(a)[i] を返す。i は 0 から順に。
    pub fn set(&mut self, i: usize, x: T) -> T {
        let ans = self.assume(i, x);
        self.a[self.p] = x;
        self.p += 1;
        let p = self.p;
        for k in 0..p.trailing_zeros() {
            for j in p - (1 << k)..p {
                self.a[j] = self.a[j] + self.a[j - (1 << k)];
            }
        }
        ans
    }

    /// a[i] = x だとしたときの ζ(a)[i]。状態は進めない。
    pub fn assume(&self, i: usize, x: T) -> T {
        assert_eq!(self.p, i);
        let (mut ans, mut s) = (x, i);
        // i から最下位ビットを 1 つずつ外した位置の a[] には、完成済みの部分木のゼータ変換が入っている
        while s != 0 {
            ans = ans + self.a[i - (s & s.wrapping_neg())];
            s &= s - 1;
        }
        ans
    }
}

/// `OnlineSubsetZeta` の逆。b[i] を順に受け取り、メビウス変換 μ(b)[i] を返す。
pub struct OnlineSubsetMobius<T> {
    p: usize,
    a: Vec<T>,
}

impl<T: Copy + Default + Sub<Output = T>> OnlineSubsetMobius<T> {
    pub fn new(log: usize) -> Self {
        Self {
            p: 0,
            a: vec![T::default(); 1 << log],
        }
    }

    pub fn set(&mut self, i: usize, x: T) -> T {
        let ans = self.assume(i, x);
        self.a[self.p] = x;
        self.p += 1;
        let p = self.p;
        for k in 0..p.trailing_zeros() {
            for j in p - (1 << k)..p {
                self.a[j] = self.a[j] - self.a[j - (1 << k)];
            }
        }
        ans
    }

    pub fn assume(&self, i: usize, x: T) -> T {
        assert_eq!(self.p, i);
        let (mut ans, mut s) = (x, i);
        while s != 0 {
            ans = ans - self.a[i - (s & s.wrapping_neg())];
            s &= s - 1;
        }
        ans
    }
}

/// or 畳み込みをオンラインで。a[i], b[i] を順に受け取り、そのたびに (a * b)[i] を返す。
/// a[i] や b[i] が、それまでに返した畳み込みの値に依存してよい。
pub struct OnlineOrConvolution<T> {
    x1: OnlineSubsetZeta<T>,
    x2: OnlineSubsetZeta<T>,
    y: OnlineSubsetMobius<T>,
}

impl<T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>> OnlineOrConvolution<T> {
    pub fn new(log: usize) -> Self {
        Self {
            x1: OnlineSubsetZeta::new(log),
            x2: OnlineSubsetZeta::new(log),
            y: OnlineSubsetMobius::new(log),
        }
    }

    pub fn set(&mut self, i: usize, ai: T, bi: T) -> T {
        let z = self.x1.set(i, ai) * self.x2.set(i, bi);
        self.y.set(i, z)
    }

    /// a[i], b[i] を仮に決めたときの (a * b)[i]。状態は進めない。
    pub fn assume(&self, i: usize, ai: T, bi: T) -> T {
        self.y.assume(i, self.x1.assume(i, ai) * self.x2.assume(i, bi))
    }
}
// endregion

// region: DivisionFreeXorConvolution
/// xor 畳み込みを、割り算(2 の逆元)を使わずに求める。2 で割れない環(mod 2^k など)で使う。$O(n^2 2^n)$。
/// https://uoj.ac/contest/103/problem/1015
pub fn division_free_xor_convolution<T>(a: &[T], b: &[T]) -> Vec<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let n = a.len();
    assert!(n.is_power_of_two() && b.len() == n);
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    let zero = T::default();
    // 変数を y = x + 1 に取り替える(上位集合についての引き算)
    let mut i = 1;
    while i < n {
        for j in (0..n).step_by(i << 1) {
            for k in 0..i {
                a[j + k] = a[j + k] - a[i + j + k];
                b[j + k] = b[j + k] - b[i + j + k];
            }
        }
        i <<= 1;
    }
    // 集合の大きさを次数に持つ多項式にして、部分集合についてのゼータ変換
    let mut fa: Vec<Vec<T>> = (0..n).map(|s| vec![zero; s.count_ones() as usize + 1]).collect();
    let mut fb = fa.clone();
    for s in 0..n {
        let k = s.count_ones() as usize;
        fa[s][k] = a[s];
        fb[s][k] = b[s];
    }
    let mut i = 1;
    while i < n {
        for j in (0..n).step_by(i << 1) {
            for k in 0..i {
                for d in 0..fa[j + k].len() {
                    fa[i + j + k][d] = fa[i + j + k][d] + fa[j + k][d];
                    fb[i + j + k][d] = fb[i + j + k][d] + fb[j + k][d];
                }
            }
        }
        i <<= 1;
    }
    // 点ごとに多項式として掛ける
    for s in 0..n {
        let m = fa[s].len();
        let mut c = vec![zero; 2 * m - 1];
        for x in 0..m {
            for y in 0..m {
                c[x + y] = c[x + y] + fa[s][x] * fb[s][y];
            }
        }
        fa[s] = c;
    }
    let mut i = 1;
    while i < n {
        for j in (0..n).step_by(i << 1) {
            for k in 0..i {
                for d in 0..fa[j + k].len() {
                    fa[i + j + k][d] = fa[i + j + k][d] - fa[j + k][d];
                }
            }
        }
        i <<= 1;
    }
    // 次数が集合の大きさを超えたぶんは、y^2 = 2y で畳む
    for s in 0..n {
        let m = s.count_ones() as usize;
        let mut x = zero;
        for i in (m..fa[s].len()).rev() {
            x = x + x + fa[s][i];
        }
        a[s] = x;
    }
    let mut i = 1;
    while i < n {
        for j in (0..n).step_by(i << 1) {
            for k in 0..i {
                a[j + k] = a[j + k] + a[i + j + k];
            }
        }
        i <<= 1;
    }
    a
}
// endregion

// region: BooleanRangeAddPointGet requires=Group,Rng
/// 長さ 2^LOG の配列(添字はビット集合)で、「lo ⊆ i ⊆ hi である i すべてに x を足す」と「i の値を取る」。
/// ビットごとに 3 通りの持ち方を選び、更新と取得のどちらも 2^(ビット数/3 程度) 個の位置だけを触る。
/// 1クエリあたり平均 $O((4/3)^{LOG})$。値は可換群。
pub struct BooleanRangeAddPointGet<M: Group> {
    log: usize,
    s: Vec<M::S>,
    /// ビットごとの持ち方: 0 はそのまま [x0, x1]、1 は [x0 + x1, x0]、2 は [x0 + x1, x1]
    mask: [u32; 3],
}

impl<M: Group> BooleanRangeAddPointGet<M> {
    /// 持ち方を乱数で決める。
    pub fn new(log: usize) -> Self {
        let mut mask = [0u32; 3];
        for i in 0..log {
            mask[rng(3) as usize] |= 1 << i;
        }
        Self {
            log,
            s: vec![M::identity(); 1 << log],
            mask,
        }
    }

    /// これから来るクエリが分かっているとき、触る位置の総数が少なくなるように持ち方を決め直す。
    /// 値を足す前に呼ぶこと。
    pub fn init_by_query(&mut self, add: &[(u32, u32)], get: &[u32]) {
        assert!(add.iter().all(|&(lo, hi)| lo & !hi == 0));
        self.mask = [0; 3];
        let eval = |mask: &[u32; 3]| -> u64 {
            let mut ans = 0u64;
            for &(lo, hi) in add {
                let s = ((lo ^ hi) & mask[0]) ^ (lo & mask[1]) ^ (!hi & mask[2]);
                ans += 1 << s.count_ones();
            }
            for &i in get {
                let s = (!i & mask[1]) ^ (i & mask[2]);
                ans += 1 << s.count_ones();
            }
            ans
        };
        let mut order: Vec<usize> = (0..self.log).collect();
        for i in 0..self.log {
            let j = rng(i as u64 + 1) as usize;
            order.swap(i, j);
        }
        for i in order {
            let mut cost = [0u64; 3];
            for k in 0..3 {
                self.mask[k] |= 1 << i;
                cost[k] = eval(&self.mask);
                self.mask[k] &= !(1 << i);
            }
            let k = (0..3).min_by_key(|&k| cost[k]).unwrap();
            self.mask[k] |= 1 << i;
        }
    }

    /// lo ⊆ i ⊆ hi である i すべてに x を足す。
    pub fn add(&mut self, lo: u32, hi: u32, x: M::S) {
        assert!(lo & !hi == 0);
        let m = self.mask;
        let a = (lo & m[0]) ^ (!hi & m[1]) ^ (lo & m[2]);
        let s = ((lo ^ hi) & m[0]) ^ (lo & m[1]) ^ (!hi & m[2]);
        let b = (lo & m[1]) ^ (!hi & m[2]);
        let inv = M::inverse(&x);
        let mut t = s;
        loop {
            let y = if (t & b).count_ones() & 1 == 1 { &inv } else { &x };
            let i = (a | t) as usize;
            self.s[i] = M::binary_operation(&self.s[i], y);
            if t == 0 {
                break;
            }
            t = (t - 1) & s;
        }
    }

    pub fn get(&self, i: u32) -> M::S {
        let m = self.mask;
        let a = i & m[0];
        let s = (!i & m[1]) ^ (i & m[2]);
        let mut ans = M::identity();
        let mut t = s;
        loop {
            ans = M::binary_operation(&ans, &self.s[(a | t) as usize]);
            if t == 0 {
                break;
            }
            t = (t - 1) & s;
        }
        ans
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Additive;

    #[test]
    fn online() {
        for log in 0..=6 {
            let n = 1usize << log;
            let a: Vec<i64> = (0..n).map(|_| rng(20) as i64 - 10).collect();
            let b: Vec<i64> = (0..n).map(|_| rng(20) as i64 - 10).collect();
            let (mut z, mut m, mut c) = (
                OnlineSubsetZeta::new(log),
                OnlineSubsetMobius::new(log),
                OnlineOrConvolution::new(log),
            );
            let mut conv = vec![0i64; n];
            for i in 0..n {
                for j in 0..n {
                    conv[i | j] += a[i] * b[j];
                }
            }
            let mut zs = Vec::new();
            for i in 0..n {
                let want: i64 = (0..=i).filter(|j| j & !i == 0).map(|j| a[j]).sum();
                assert_eq!(z.assume(i, a[i]), want);
                assert_eq!(z.set(i, a[i]), want);
                zs.push(want);
                // ゼータ変換した列を入れると元に戻る
                assert_eq!(m.set(i, want), a[i]);
                assert_eq!(c.assume(i, a[i], b[i]), conv[i]);
                assert_eq!(c.set(i, a[i], b[i]), conv[i]);
            }
        }
    }

    #[test]
    fn xor_conv_without_division() {
        for log in 0..=6 {
            let n = 1usize << log;
            for _ in 0..5 {
                let a: Vec<i64> = (0..n).map(|_| rng(20) as i64 - 10).collect();
                let b: Vec<i64> = (0..n).map(|_| rng(20) as i64 - 10).collect();
                let mut want = vec![0i64; n];
                for i in 0..n {
                    for j in 0..n {
                        want[i ^ j] += a[i] * b[j];
                    }
                }
                assert_eq!(division_free_xor_convolution(&a, &b), want);
            }
        }
    }

    #[test]
    fn boolean_range_add() {
        for _ in 0..200 {
            let log = rng(8) as usize;
            let n = 1u32 << log;
            let qs: Vec<(u32, u32, i64)> = (0..30)
                .map(|_| {
                    let (x, y) = (rng(n as u64) as u32, rng(n as u64) as u32);
                    (x & y, x | y, rng(10) as i64)
                })
                .collect();
            let mut ds = BooleanRangeAddPointGet::<Additive<i64>>::new(log);
            if rng(2) == 0 {
                let adds: Vec<(u32, u32)> = qs.iter().map(|q| (q.0, q.1)).collect();
                ds.init_by_query(&adds, &(0..n).collect::<Vec<_>>());
            }
            let mut naive = vec![0i64; n as usize];
            for &(lo, hi, x) in &qs {
                ds.add(lo, hi, x);
                for i in 0..n {
                    if lo & !i == 0 && i & !hi == 0 {
                        naive[i as usize] += x;
                    }
                }
                let i = rng(n as u64) as u32;
                assert_eq!(ds.get(i), naive[i as usize]);
            }
            for i in 0..n {
                assert_eq!(ds.get(i), naive[i as usize]);
            }
        }
    }
}
