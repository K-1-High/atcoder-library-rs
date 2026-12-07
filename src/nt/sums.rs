//! 移植元: https://maspypy.github.io/library/nt/ の
//! convex_floor_sum, sigma_0_sum, mertens, range_rational_count, count_by_factor_type, prime_sum_mod4, prime_sum_mod6

use crate::enumerate::basic::floor_range;
use crate::modint::linear::floor_sum_of_linear;
use crate::nt::prime::{mobius_table, prime_table};
use crate::nt::prime_sum::{ArrayOnFloor, PrimeSum};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;

// region: ConvexFloorSum
// (a, b) に (c, d) を、f が成り立つかぎり足す(回数は倍々に探す)
fn cfs_max_add(f: &dyn Fn(usize, usize) -> bool, a: &mut usize, b: &mut usize, c: usize, d: usize) {
    if !f(*a + c, *b + d) {
        return;
    }
    *a += c;
    *b += d;
    cfs_max_add(f, a, b, c + c, d + d);
    if f(*a + c, *b + d) {
        *a += c;
        *b += d;
    }
}

/// 凸で非負で単調増加な関数 f について Σ_{x=0}^{n-1} floor(f(x))。
/// `above(x, y)` は y > f(x)、`slope(x, a, b)` は f'(x) >= a / b。
/// グラフの下の格子点の凸包を Stern-Brocot 木でたどるので、凸包の辺の数に比例する時間で済む
/// (floor(N / x) の和なら $O(N^{1/3} \log N)$)。https://qoj.ac/contest/1195/problem/6188
pub fn convex_floor_sum(n: usize, above: impl Fn(usize, usize) -> bool, slope: impl Fn(usize, usize, usize) -> bool) -> u128 {
    if n == 0 {
        return 0;
    }
    assert!(!above(0, 0));
    let check = |x: usize, y: usize| x < n && above(x, y);
    let (mut x, mut y) = (0usize, 0usize);
    cfs_max_add(&|x, y| !above(x, y), &mut x, &mut y, 0, 1);
    y += 1;
    // 答えの 2 倍を持つ。[0, 1) × [1, y)
    let mut ans: u128 = 2 * (y as u128 - 1);
    let add_ans = |x: &mut usize, y: &mut usize, a: usize, b: usize, ans: &mut u128| {
        let (x0, y0) = (*x, *y);
        cfs_max_add(&check, x, y, a, b);
        let k = ((*x - x0) / a) as u128;
        let (dx, dy) = ((*x - x0) as u128, (*y - y0) as u128);
        *ans += 2 * (y0 as u128 - 1) * dx;
        *ans += (dx + 1) * (dy + 1) - (k + 1);
    };
    add_ans(&mut x, &mut y, 1, 0, &mut ans);
    let mut sbt = vec![(1usize, 0usize, 0usize, 1usize)];
    while x < n - 1 {
        let (mut a, mut b, mut c, mut d) = *sbt.last().unwrap();
        if !check(x + c, y + d) {
            sbt.pop();
            continue;
        }
        let (cc, dd) = (c, d);
        cfs_max_add(
            &|a, b| x + a < n && !above(x + a, y + b) && !slope(x + a, dd, cc),
            &mut a,
            &mut b,
            c,
            d,
        );
        if check(x + a + c, y + b + d) {
            cfs_max_add(&|a, b| check(x + a, y + b), &mut c, &mut d, a, b);
            sbt.push((a, b, c, d));
            continue;
        }
        add_ans(&mut x, &mut y, c, d, &mut ans);
    }
    ans / 2
}
// endregion

// region: Sigma0Sum requires=ConvexFloorSum

/// 約数の個数の和 Σ_{k=1}^{n} σ_0(k) = Σ floor(n / i) を $O(\sqrt n)$ で。
pub fn sigma_0_sum_small(n: usize) -> u128 {
    let sq = n.isqrt();
    2 * (1..=sq).map(|d| (n / d) as u128).sum::<u128>() - sq as u128 * sq as u128
}

/// 同じ和を $O(n^{1/3} \log n)$ で。https://oeis.org/A006218
pub fn sigma_0_sum_large(n: usize) -> u128 {
    let sq = n.isqrt();
    // f(x) = n / (sq - x)
    let above = |x: usize, y: usize| y as u128 * (sq - x) as u128 > n as u128;
    let slope = |x: usize, a: usize, b: usize| {
        let x = (sq - x) as u128;
        a as u128 * x * x <= n as u128 * b as u128
    };
    2 * convex_floor_sum(sq, above, slope) - sq as u128 * sq as u128
}

/// Σ_{k=1}^{n} σ_0(k)。n の大きさで方法を選ぶ。
pub fn sigma_0_sum(n: usize) -> u128 {
    if n < 100_000_000_000_000 {
        sigma_0_sum_small(n)
    } else {
        sigma_0_sum_large(n)
    }
}
// endregion

// region: Mertens requires=ArrayOnFloor,PrimeTable,FloorRange
/// メビウス関数の累積和 M(x) = Σ_{k<=x} μ(k) を、x = floor(N / d) の形の値すべてについて持つ。$O(N^{2/3})$。
pub struct Mertens {
    sum: ArrayOnFloor<i64>,
}

impl Mertens {
    pub fn new(n: usize) -> Self {
        let mut sum = ArrayOnFloor::new(n, 0i64);
        let k = ((n as f64).powf(0.67) as usize).clamp(1, n.max(1));
        let mu = mobius_table(k);
        let mut a = vec![0i64; k + 1];
        for i in 1..=k {
            a[i] = a[i - 1] + mu[i];
        }
        for i in 0..sum.len() {
            let m = sum.get_floor(i);
            if m <= k {
                sum.dat[i] = a[m];
                continue;
            }
            // Σ_{x} M(floor(m / x)) = 1
            let mut ans = 1i64;
            floor_range(
                m,
                |q, l, r| {
                    if q != m {
                        ans -= *sum.get(q) * (r - l) as i64;
                    }
                },
                true,
                false,
            );
            sum.dat[i] = ans;
        }
        Self { sum }
    }

    /// M(x)。x は floor(N / d) の形の値。
    pub fn get(&self, x: usize) -> i64 {
        *self.sum.get(x)
    }
}
// endregion

// region: RangeRationalCount requires=Mertens,FloorSumOfLinear
/// 分母が N 以下の既約分数を数える・小さい順に k 番目を求める。
pub struct RangeRationalCount {
    n: usize,
    /// [0, 1) にある個数。
    pub total: usize,
    m: Mertens,
}

impl RangeRationalCount {
    pub fn new(n: usize) -> Self {
        let mut res = Self {
            n,
            total: 0,
            m: Mertens::new(n),
        };
        res.total = res.count(1, 1);
        res
    }

    /// [0, a/b) にある、分母 N 以下の既約分数の個数(a <= b)。
    pub fn count(&self, a: usize, b: usize) -> usize {
        assert!(a <= b);
        if a == 0 {
            return 0;
        }
        // 最後に「a/b 自身が数える対象か」を分母で判定するので、既約にしておく(元は既約で渡す前提)
        let g = {
            let (mut x, mut y) = (a, b);
            while y != 0 {
                (x, y) = (y, x % y);
            }
            x
        };
        let (a, b) = (a / g, b / g);
        // まず [0, a/b] を数える。分母 q の(既約とは限らない)分数の数を、メビウス関数でふるう
        let mut ans = 1i128;
        floor_range(
            self.n,
            |q, l, r| ans += self.m.get(q) as i128 * floor_sum_of_linear(l as i64, r as i64, a as i64, 0, b as i64),
            true,
            false,
        );
        if b <= self.n {
            ans -= 1;
        }
        ans as usize
    }

    /// [0, 1) の中で小さい方から k 番目(0 始まり)の既約分数 (分子, 分母)。Stern-Brocot 木を降りる。
    pub fn kth(&self, k: usize) -> (usize, usize) {
        assert!(k < self.total);
        let n = self.n;
        let mut memo: FxHashMap<(usize, usize), usize> = FxHashMap::default();
        let mut query = |a: usize, b: usize| *memo.entry((a, b)).or_insert_with(|| self.count(a, b));
        // (a/b) は「それより小さい分数が k 個以下」である最大のもの
        let (mut a, mut b, mut c, mut d) = (0usize, 1usize, 1usize, 1usize);
        while b + d <= n {
            // 右に進む
            let (mut l, mut r) = (0usize, 1usize);
            while b + r * d <= n && query(a + r * c, b + r * d) <= k {
                (l, r) = (r, 2 * r);
            }
            while l + 1 < r {
                let m = l + (r - l) / 2;
                if b + m * d <= n && query(a + m * c, b + m * d) <= k {
                    l = m;
                } else {
                    r = m;
                }
            }
            a += l * c;
            b += l * d;
            // 左に進む
            let (mut l, mut r) = (0usize, 1usize);
            while r * b + d <= n && query(r * a + c, r * b + d) > k {
                (l, r) = (r, 2 * r);
            }
            while l + 1 < r {
                let m = l + (r - l) / 2;
                if m * b + d <= n && query(m * a + c, m * b + d) > k {
                    l = m;
                } else {
                    r = m;
                }
            }
            c += l * a;
            d += l * b;
        }
        (a, b)
    }
}
// endregion

// region: CountByFactorType requires=PrimeSum
/// 1 以上 N 以下の整数を「素因数分解の指数を降順に並べた列」(270 = 2·3³·5 なら [3, 1, 1])で分類して数える。
/// N = 10^9 で 1324 種類。https://atcoder.jp/contests/xmascon20/tasks/xmascon20_d
pub fn count_by_factor_type(n: usize) -> BTreeMap<Vec<u32>, usize> {
    let mut ans: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
    if n == 0 {
        return ans;
    }
    let sq = n.isqrt();
    let ps: Vec<usize> = prime_table(sq).into_iter().map(|p| p).collect();
    let pc = PrimeSum::<i64>::count(n);
    ans.insert(Vec::new(), 1);
    if pc.get(n) > 0 {
        ans.insert(vec![1], pc.get(n) as usize);
    }
    fn add(mut f: Vec<u32>, k: u32) -> Vec<u32> {
        let mut p = f.len();
        f.push(k);
        while 0 < p && f[p - 1] < f[p] {
            f.swap(p - 1, p);
            p -= 1;
        }
        f
    }
    // t = u × ps[i]^k(u の指数の型が us、u の素因数は ps[i] より小さい)
    fn dfs(
        t: usize,
        i: usize,
        k: u32,
        us: &[u32],
        n: usize,
        ps: &[usize],
        pc: &PrimeSum<i64>,
        ans: &mut BTreeMap<Vec<u32>, usize>,
    ) {
        *ans.entry(add(us.to_vec(), k + 1)).or_insert(0) += 1;
        let uk = add(us.to_vec(), k);
        // もう 1 つ、ps[i] より大きい素数を 1 個掛ける
        let cnt = pc.get(n / t) - pc.get(ps[i]);
        if cnt > 0 {
            *ans.entry(add(uk.clone(), 1)).or_insert(0) += cnt as usize;
        }
        if t * ps[i] <= n / ps[i] {
            dfs(t * ps[i], i, k + 1, us, n, ps, pc, ans);
        }
        for j in i + 1..ps.len() {
            if t * ps[j] > n / ps[j] {
                break;
            }
            dfs(t * ps[j], j, 1, &uk, n, ps, pc, ans);
        }
    }
    for i in 0..ps.len() {
        dfs(ps[i], i, 1, &[], n, &ps, &pc, &mut ans);
    }
    ans
}
// endregion

// region: PrimeSumMod requires=PrimeSum
/// 素数を余りで 2 つの組に分けたときの、個数または和。`get(x)` が (1 つ目の組, 2 つ目の組)。
/// 「組に入る数の指示関数」と「指標(±1)」という 2 つの完全乗法的関数の素数和から、足し引きで取り出す。
pub struct PrimeSumMod {
    a: PrimeSum<i128>,
    b: PrimeSum<i128>,
}

impl PrimeSumMod {
    /// x 以下の素数のうち (4 で割って 1 余るもの, 3 余るもの) の個数。
    pub fn count_mod4(n: usize) -> Self {
        Self {
            a: PrimeSum::new(n, |x| x.div_ceil(2) as i128),
            b: PrimeSum::new(n, |x| ((x + 3) % 4 <= 1) as i128),
        }
    }

    /// (4 で割って 1 余る素数の和, 3 余る素数の和)。
    pub fn sum_mod4(n: usize) -> Self {
        let a = PrimeSum::new(n, |x| {
            let m = x.div_ceil(2) as i128;
            m * m
        });
        let b = PrimeSum::new(n, |x| {
            let m = x.div_ceil(2) as i128;
            if m % 2 == 0 { -m } else { m }
        });
        Self { a, b }
    }

    // 6 と互いに素な x 以下の正の整数の個数
    fn cnt6(x: usize) -> i128 {
        ((x + 2) / 3) as i128 - (x % 6 == 4) as i128
    }

    /// (6 で割って 1 余る素数, 5 余る素数) の個数。
    pub fn count_mod6(n: usize) -> Self {
        Self {
            a: PrimeSum::new(n, Self::cnt6),
            b: PrimeSum::new(n, |x| ((x + 5) % 6 <= 3) as i128),
        }
    }

    /// (6 で割って 1 余る素数の和, 5 余る素数の和)。
    pub fn sum_mod6(n: usize) -> Self {
        let a = PrimeSum::new(n, |x| {
            let m = Self::cnt6(x);
            let k = m / 2;
            6 * k * k + if m % 2 == 0 { 0 } else { 6 * k + 1 }
        });
        let b = PrimeSum::new(n, |x| {
            let m = Self::cnt6(x);
            let k = m / 2;
            -4 * k + if m % 2 == 0 { 0 } else { 6 * k + 1 }
        });
        Self { a, b }
    }

    /// x は floor(N / i) の形の値。
    pub fn get(&self, x: usize) -> (i128, i128) {
        let (a, b) = (self.a.get(x), self.b.get(x));
        ((a + b) / 2, (a - b) / 2)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nt::prime::{factor, is_prime};
    fn rng(lim: usize) -> usize {
        crate::random::rng(lim as u64) as usize
    }

    #[test]
    fn sigma0() {
        let mut s = 0u128;
        for n in 0..3000usize {
            if n > 0 {
                s += (1..=n).filter(|d| n % d == 0).count() as u128;
            }
            assert_eq!(sigma_0_sum_small(n), s);
            assert_eq!(sigma_0_sum_large(n), s, "{n}");
        }
        for _ in 0..300 {
            let n = rng(1 << (10 + rng(30)));
            assert_eq!(sigma_0_sum_large(n), sigma_0_sum_small(n), "{n}");
        }
        for _ in 0..5 {
            let n = 1_000_000_000_000 + rng(9_000_000_000_000);
            assert_eq!(sigma_0_sum_large(n), sigma_0_sum_small(n), "{n}");
        }
        // 10^18 でも桁あふれせずに終わる
        assert!(sigma_0_sum(1_000_000_000_000_000_000usize) > 4 * 10u128.pow(19));
    }

    #[test]
    fn convex_generic() {
        // f(x) = x^2 / k
        for _ in 0..300 {
            let (n, k) = (rng(300), 1 + rng(50));
            let want: u128 = (0..n).map(|x| (x * x / k) as u128).sum();
            let got = convex_floor_sum(n, |x, y| y * (k) > x * x, |x, a, b| 2 * x * b >= a * (k));
            assert_eq!(got, want, "{n} {k}");
        }
    }

    #[test]
    fn mertens_and_rational() {
        for n in 1..400usize {
            let m = Mertens::new(n);
            let mu = mobius_table(n);
            let mut pre = vec![0i64; n + 1];
            for i in 1..=n {
                pre[i] = pre[i - 1] + mu[i];
            }
            for d in 1..=n {
                assert_eq!(m.get(n / d), pre[n / d]);
            }
        }
        let gcd = |mut a: usize, mut b: usize| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        for n in 1..40usize {
            let rc = RangeRationalCount::new(n);
            let mut fr: Vec<(usize, usize)> = Vec::new();
            for b in 1..=n {
                for a in 0..b {
                    if gcd(a, b) == 1 {
                        fr.push((a, b));
                    }
                }
            }
            fr.sort_by(|x, y| (x.0 * y.1).cmp(&(y.0 * x.1)));
            assert_eq!(rc.total, fr.len());
            for (k, &f) in fr.iter().enumerate() {
                assert_eq!(rc.kth(k), f, "{n} {k}");
            }
            for _ in 0..50 {
                let b = 1 + rng(2 * n);
                let a = rng(b + 1);
                assert_eq!(rc.count(a, b), fr.iter().filter(|f| f.0 * (b) < (a * f.1)).count());
            }
        }
    }

    #[test]
    fn factor_type() {
        for n in (0..300usize).chain([1000, 5000, 20000]) {
            let mut want: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
            for x in 1..=n {
                let mut t: Vec<u32> = factor(x).into_iter().map(|(_, e)| e as u32).collect();
                t.sort_unstable_by(|a, b| b.cmp(a));
                *want.entry(t).or_insert(0) += 1;
            }
            assert_eq!(count_by_factor_type(n), want, "{n}");
        }
    }

    #[test]
    fn prime_sum_mod() {
        for n in [1usize, 2, 3, 10, 100, 1000, 5000] {
            let (c4, s4, c6, s6) = (
                PrimeSumMod::count_mod4(n),
                PrimeSumMod::sum_mod4(n),
                PrimeSumMod::count_mod6(n),
                PrimeSumMod::sum_mod6(n),
            );
            for d in 1..=n {
                let x = n / d;
                let ps: Vec<usize> = (2..=x).filter(|&p| is_prime(p)).collect();
                let f = |m: usize, r: usize| {
                    (
                        ps.iter().filter(|&&p| p % m == r).count() as i128,
                        ps.iter().filter(|&&p| p % m == r).map(|&p| p as i128).sum::<i128>(),
                    )
                };
                assert_eq!(c4.get(x), (f(4, 1).0, f(4, 3).0));
                assert_eq!(s4.get(x), (f(4, 1).1, f(4, 3).1));
                assert_eq!(c6.get(x), (f(6, 1).0, f(6, 5).0));
                assert_eq!(s6.get(x), (f(6, 1).1, f(6, 5).1));
            }
        }
    }
}
