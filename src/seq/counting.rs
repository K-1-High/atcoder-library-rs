//! 移植元: https://maspypy.github.io/library/seq/famous/ の
//! bell_number, bell_number_large, catalan_convolution, de_bruijn, eulerian_number, fibonacci, gray_code,
//! harmonic, indecomposable_permutations, narayana, partition_number, riemann_zeta_even,
//! stirling_number_1, stirling_number_2, stirling_number_query

use crate::modint::binomial::Binomial;
use crate::modint::linear::power_table_2;
use crate::nt::prime::is_prime;
use crate::poly::fps::{coef_of_rational_fps, fps_div, fps_exp, fps_inv, fps_pow, poly_taylor_shift};
use crate::poly::ntt::convolution;
use crate::seq::famous::{bernoulli_number, single_bernoulli};
use ac_library::{Modulus, StaticModInt};

// region: BellNumber requires=Binomial,Fps
/// ベル数 B_0, ..., B_n(n 個の区別できるものをグループに分ける方法の数)。exp(e^x - 1) の係数。$O(N \log N)$。
pub fn bell_number<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
    let mut binom = Binomial::<StaticModInt<M>>::new(n);
    let mut f: Vec<_> = (0..=n).map(|i| binom.ifact(i)).collect();
    f[0] = StaticModInt::raw(0);
    let mut f = fps_exp(&f);
    for (i, x) in f.iter_mut().enumerate() {
        *x *= binom.fact(i);
    }
    f
}

/// 法 p が小さい素数のときの B_n。B_{n+p} ≡ B_n + B_{n+1} (mod p) という漸化式を使う。$O(p \log p \log n)$。
pub fn bell_number_large<M: Modulus>(n: usize) -> StaticModInt<M> {
    let n = n as u64;
    let p = M::VALUE as usize;
    let mut binom = Binomial::<StaticModInt<M>>::new(p - 1);
    let mut f: Vec<_> = (0..p).map(|i| binom.ifact(i)).collect();
    f[0] = StaticModInt::raw(0);
    let mut f = fps_exp(&f);
    for (i, x) in f.iter_mut().enumerate() {
        *x *= binom.fact(i);
    }
    let mut g = vec![StaticModInt::<M>::raw(0); p + 1];
    g[0] += 1;
    g[p - 1] -= 1;
    g[p] -= 1;
    let mut f = convolution(&f, &g);
    f.truncate(p);
    coef_of_rational_fps(&f, &g, n as usize)
}
// endregion

// region: SeqFamousSmall requires=Binomial,PowerTable,Ntt
/// カタラン数の母関数 C(x) の pow 乗の x^n の係数。
pub fn catalan_convolution<M: Modulus>(pow: i64, n: i64, binom: &mut Binomial<StaticModInt<M>>) -> StaticModInt<M> {
    if pow == 0 {
        return StaticModInt::new((n == 0) as u32);
    }
    StaticModInt::<M>::new(pow) * StaticModInt::<M>::new(2 * n + pow).inv() * binom.c(2 * n + pow, n)
}

/// オイラリアン数の表 a[d][k](d <= n、k <= kmax)。Σ_n n^d x^n = A_d(x) / (1 - x)^{d+1} の A_d の係数で、
/// k >= 1 では「上昇が k - 1 個の d 次の順列の数」。https://oeis.org/A123125
pub fn eulerian_number_2d<M: Modulus>(n: usize, kmax: usize) -> Vec<Vec<StaticModInt<M>>> {
    let mut a = vec![vec![StaticModInt::<M>::raw(0); kmax + 1]; n + 1];
    a[0][0] = StaticModInt::raw(1);
    for d in 0..n {
        for k in 1..=kmax {
            a[d + 1][k] = a[d][k] * k + a[d][k - 1] * (d as i64 - k as i64 + 2);
        }
    }
    a
}

/// オイラリアン数の n 行目(長さ n + 1)。$O(N \log N)$。
pub fn eulerian_number_n<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
    let mut binom = Binomial::<StaticModInt<M>>::new(n + 1);
    let f = power_table_2::<M>(n, n);
    let g: Vec<_> = (0..=n)
        .map(|k| {
            if k % 2 == 1 {
                -binom.c(n as i64 + 1, k as i64)
            } else {
                binom.c(n as i64 + 1, k as i64)
            }
        })
        .collect();
    let mut f = convolution(&f, &g);
    f.truncate(n + 1);
    f
}

/// フィボナッチ数 F_n(0, 1, 1, 2, 3, 5, ...)。$O(\log n)$。
pub fn fibonacci<M: Modulus>(n: usize) -> StaticModInt<M> {
    let mut n = n as u64;
    let (mut f, mut res) = (
        (StaticModInt::<M>::raw(0), StaticModInt::<M>::raw(1)),
        (StaticModInt::<M>::raw(1), StaticModInt::<M>::raw(0)),
    );
    while n > 0 {
        let ((a, b), (c, d)) = (f, res);
        if n & 1 == 1 {
            res = (a * c + b * d, b * c + (a + b) * d);
        }
        f = (a * a + b * b, b * (a + a + b));
        n >>= 1;
    }
    res.1
}

/// (0, 0) から (a, b) へ、右か上に進み、対角線 y = x を上に越えない経路(a >= b)のうち、ちょうど k 回曲がるものの数。
/// ふつうのナラヤナ数 N(n, k) は (n, n, 2k - 1)。https://atcoder.jp/contests/agc070/tasks/agc070_c
pub fn narayana_number<M: Modulus>(a: i64, b: i64, k: i64, binom: &mut Binomial<StaticModInt<M>>) -> StaticModInt<M> {
    assert!(0 <= a && 0 <= b && 0 <= k);
    if a < b {
        return StaticModInt::raw(0);
    }
    if b == 0 {
        return StaticModInt::new((k == 0) as u32);
    }
    if k % 2 == 1 {
        let k = (k - 1) / 2;
        return binom.c(a - 1, k) * binom.c(b - 1, k) - binom.c(a - 1, k - 1) * binom.c(b - 1, k + 1);
    }
    let k = k / 2;
    binom.c(a - 1, k) * binom.c(b - 1, k - 1) - binom.c(a - 1, k - 1) * binom.c(b - 1, k)
}

// endregion

// region: PartitionNumber requires=Fps
/// 分割数 p(0), ..., p(n)。オイラーの五角数定理の逆数。$O(N \log N)$。
pub fn partition_number<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
    let mut f = vec![StaticModInt::<M>::raw(0); n + 1];
    let m = (n as f64).sqrt() as i64 + 10;
    for x in -m..m {
        let d = x * (3 * x - 1) / 2;
        if d <= n as i64 {
            f[d as usize] += if x % 2 == 0 { 1 } else { -1 };
        }
    }
    fps_inv(&f)
}

/// n を k 個の正の整数に分割する方法の数 p[n][k] の表。$O(N K)$。
pub fn partition_number_2d<M: Modulus>(n_max: usize, k_max: usize) -> Vec<Vec<StaticModInt<M>>> {
    let mut dp = vec![vec![StaticModInt::<M>::raw(0); k_max + 1]; n_max + 1];
    dp[0][0] = StaticModInt::raw(1);
    for n in 1..=n_max {
        for k in 1..=k_max {
            // 最小が 1 のものと、全部を 1 減らせるもの
            dp[n][k] = dp[n - 1][k - 1];
            if n >= k {
                let x = dp[n - k][k];
                dp[n][k] += x;
            }
        }
    }
    dp
}
// endregion

// region: IndecomposablePermutations requires=Fps
/// 分解できない順列の数(n = 0, ..., N)。長さが正の前半と後半に分けて「前半の全部 < 後半の全部」とできないもの。
/// https://oeis.org/A003319
pub fn indecomposable_permutations<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
    let mut f = Vec::with_capacity(n + 1);
    let mut x = StaticModInt::<M>::raw(1);
    for i in 0..=n {
        f.push(x);
        x *= i + 1;
    }
    let mut f = fps_inv(&f);
    for x in f.iter_mut() {
        *x = -*x;
    }
    f[0] += 1;
    f
}
// endregion

// region: RiemannZetaEven requires=Bernoulli
/// ζ(n) = c_n π^n となる有理数 c_n(n は 2 以上の偶数)を、添字 0..=N の列で返す。それ以外の添字は 0。
/// [0, 0, 1/6, 0, 1/90, ...]
pub fn riemann_zeta_even<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
    let mut b = bernoulli_number::<M>(n);
    let mut binom = Binomial::<StaticModInt<M>>::new(n);
    let mut pow = StaticModInt::<M>::new(4).inv();
    for i in 0..=n {
        pow += pow;
        if i <= 1 || i % 2 == 1 {
            b[i] = StaticModInt::raw(0);
            continue;
        }
        b[i] *= binom.ifact(i) * pow;
        if i & 2 == 0 {
            b[i] = -b[i];
        }
    }
    b
}

/// `riemann_zeta_even` の n 番目だけ。$O(N)$。
pub fn single_riemann_zeta_even<M: Modulus>(n: usize) -> StaticModInt<M> {
    assert!(n % 2 == 0);
    let mut binom = Binomial::<StaticModInt<M>>::new(n);
    let x =
        single_bernoulli::<M>(n) * StaticModInt::<M>::new(2).pow(n as u64) * binom.ifact(n) / StaticModInt::<M>::new(2);
    if n % 4 == 0 { -x } else { x }
}
// endregion

// region: StirlingNumber1 requires=Binomial,Fps
/// 第1種スターリング数の表 c(n, k)(n 個を k 個の巡回列に分ける方法の数)。`sgn` なら符号つき(下降冪 x(x-1)...(x-n+1) の係数)。
pub fn stirling_number_1_2d<M: Modulus>(nmax: usize, kmax: usize, sgn: bool) -> Vec<Vec<StaticModInt<M>>> {
    let mut a = vec![vec![StaticModInt::<M>::raw(0); kmax + 1]; nmax + 1];
    a[0][0] = StaticModInt::raw(1);
    for i in 1..=nmax {
        for j in 0..=i.min(kmax) {
            let mut x = -a[i - 1][j] * (i - 1);
            if j > 0 {
                x += a[i - 1][j - 1];
            }
            a[i][j] = x;
        }
    }
    if !sgn {
        for n in 0..=nmax {
            for i in 0..=n.min(kmax) {
                if (n + i) % 2 == 1 {
                    a[n][i] = -a[n][i];
                }
            }
        }
    }
    a
}

/// n を固定した c(n, 0), ..., c(n, n)。x(x+1)...(x+n-1) を、半分の積を平行移動して倍にしていく。$O(N \log N)$。
pub fn stirling_number_1_n<M: Modulus>(n: usize, sgn: bool) -> Vec<StaticModInt<M>> {
    fn rec<M: Modulus>(n: usize) -> Vec<StaticModInt<M>> {
        if n == 0 {
            return vec![StaticModInt::raw(1)];
        }
        if n == 1 {
            return vec![StaticModInt::raw(0), StaticModInt::raw(1)];
        }
        let f = rec::<M>(n / 2);
        let g = poly_taylor_shift(&f, StaticModInt::new(n / 2));
        let mut f = convolution(&f, &g);
        if n & 1 == 1 {
            f = convolution(&f, &[StaticModInt::new(n - 1), StaticModInt::raw(1)]);
        }
        f
    }
    let mut f = rec::<M>(n);
    if sgn {
        for i in 0..=n {
            if (n + i) % 2 == 1 {
                f[i] = -f[i];
            }
        }
    }
    f
}

/// k を固定した c(0, k), ..., c(n_max, k)。(-log(1 - x))^k / k! の係数。$O(N \log N)$。
pub fn stirling_number_1_k<M: Modulus>(k: usize, n_max: usize, sgn: bool) -> Vec<StaticModInt<M>> {
    let mut res = vec![StaticModInt::<M>::raw(0); n_max + 1];
    if n_max < k {
        return res;
    }
    let lim = n_max - k;
    let mut binom = Binomial::<StaticModInt<M>>::new(n_max + 1);
    let f: Vec<_> = (0..=lim).map(|i| binom.inv(i + 1)).collect();
    let f = fps_pow(&f, k);
    let cf = binom.ifact(k);
    for i in 0..=lim {
        let x = cf * f[i] * binom.fact(k + i);
        res[k + i] = if sgn && i % 2 == 1 { -x } else { x };
    }
    res
}

/// (1 + 0 x)(1 + 1 x)...(1 + (n - 1) x) の x^0, ..., x^k の係数(c(n, n), c(n, n - 1), ... の順)。
/// n が大きくても $O(K \log K)$。
pub fn stirling_number_1_suffix<M: Modulus>(n: usize, k: usize) -> Vec<StaticModInt<M>> {
    let n = n as u64;
    // (e^{n x} - 1) / (e^x - 1) の係数が冪和。log を取ってから exp で戻す
    let mut binom = Binomial::<StaticModInt<M>>::new(k + 1);
    let (mut num, mut den) = (Vec::with_capacity(k + 1), Vec::with_capacity(k + 1));
    let mut pow_n = StaticModInt::<M>::raw(1);
    for i in 0..=k {
        pow_n *= n;
        num.push(binom.ifact(i + 1) * pow_n);
        den.push(binom.ifact(i + 1));
    }
    let s = fps_div(&num, &den);
    let mut log_f = vec![StaticModInt::<M>::raw(0); k + 1];
    for i in 1..=k {
        let x = s[i] * binom.fact(i) * binom.inv(i);
        log_f[i] = if i % 2 == 1 { x } else { -x };
    }
    fps_exp(&log_f)
}
// endregion

// region: StirlingNumber2 requires=Binomial,Fps,PowerTable
/// 第2種スターリング数の表 S(n, k)(区別できる n 個を、区別しない k 個の空でないグループに分ける方法の数)。
pub fn stirling_number_2_2d<M: Modulus>(nmax: usize, kmax: usize) -> Vec<Vec<StaticModInt<M>>> {
    let mut a = vec![vec![StaticModInt::<M>::raw(0); kmax + 1]; nmax + 1];
    a[0][0] = StaticModInt::raw(1);
    for i in 1..=nmax {
        for j in 0..=i.min(kmax) {
            let mut x = StaticModInt::<M>::raw(0);
            if j > 0 {
                x += a[i - 1][j - 1];
            }
            if j < i {
                x += a[i - 1][j] * j;
            }
            a[i][j] = x;
        }
    }
    a
}

/// n を固定した S(n, 0), ..., S(n, k_max)。包除の式を畳み込み1回で。$O(K \log K)$。
pub fn stirling_number_2_n<M: Modulus>(n: usize, k_max: usize) -> Vec<StaticModInt<M>> {
    let n = n as u64;
    let mut binom = Binomial::<StaticModInt<M>>::new(k_max);
    let mut a = power_table_2::<M>(n as usize, k_max);
    let mut b = Vec::with_capacity(k_max + 1);
    for i in 0..=k_max {
        a[i] *= binom.ifact(i);
        b.push(if i % 2 == 1 { -binom.ifact(i) } else { binom.ifact(i) });
    }
    let mut f = convolution(&a, &b);
    f.truncate(k_max + 1);
    f
}

/// k を固定した S(0, k), ..., S(n_max, k)。(e^x - 1)^k / k! の係数。$O(N \log N)$。
pub fn stirling_number_2_k<M: Modulus>(k: usize, n_max: usize) -> Vec<StaticModInt<M>> {
    let mut res = vec![StaticModInt::<M>::raw(0); n_max + 1];
    if k > n_max {
        return res;
    }
    let lim = n_max - k;
    let mut binom = Binomial::<StaticModInt<M>>::new(n_max + 1);
    let f: Vec<_> = (0..=lim).map(|i| binom.ifact(i + 1)).collect();
    let f = fps_pow(&f, k);
    let cf = binom.ifact(k);
    for i in 0..=lim {
        res[k + i] = binom.fact(k + i) * f[i] * cf;
    }
    res
}
// endregion

// region: Surjection requires=StirlingNumber2
/// n 元集合から k 元集合への全射の個数を、k = 0, ..., k_max について。S(n, k) k! に等しい。$O(K \log K)$。
pub fn surjection_n<M: Modulus>(n: usize, k_max: usize) -> Vec<StaticModInt<M>> {
    let n = n as u64;
    let mut f = stirling_number_2_n::<M>(n as usize, k_max);
    let mut fc = StaticModInt::<M>::new(1);
    for (i, x) in f.iter_mut().enumerate() {
        *x *= fc;
        fc *= StaticModInt::<M>::new(i + 1);
    }
    f
}

/// n 元集合から k 元集合への全射の個数を、n = 0, ..., n_max について。$O(N \log N)$。
pub fn surjection_k<M: Modulus>(k: usize, n_max: usize) -> Vec<StaticModInt<M>> {
    let mut f = stirling_number_2_k::<M>(k, n_max);
    let fc = (1..=k).fold(StaticModInt::<M>::new(1), |x, i| x * StaticModInt::<M>::new(i));
    f.iter_mut().for_each(|x| *x *= fc);
    f
}

/// 全射の個数の表 `res[n][k]`(n <= nmax, k <= kmax)。
pub fn surjection_2d<M: Modulus>(nmax: usize, kmax: usize) -> Vec<Vec<StaticModInt<M>>> {
    let mut a = stirling_number_2_2d::<M>(nmax, kmax);
    let mut fc = StaticModInt::<M>::new(1);
    for k in 0..=kmax {
        for row in a.iter_mut() {
            if k < row.len() {
                row[k] *= fc;
            }
        }
        fc *= StaticModInt::<M>::new(k + 1);
    }
    a
}
// endregion

// region: StirlingNumberQuery requires=IsPrime
/// 小さい素数 p を法とする二項係数・スターリング数を、n, k が大きくても答える。
/// 前計算 $O(p^2)$、1回 $O(\log_p n)$(Lucas の定理とその類似)。
pub struct StirlingNumberQuery {
    p: usize,
    memo_c: Vec<Vec<usize>>,
    memo_s1: Vec<Vec<usize>>,
    memo_s2: Vec<Vec<usize>>,
}

impl StirlingNumberQuery {
    /// p <= 2^15 の素数。
    pub fn new(p: usize) -> Self {
        assert!(is_prime(p) && p <= 1 << 15);
        let n = p;
        let (mut c, mut s1, mut s2) = (vec![vec![1usize]], vec![vec![1usize]], vec![vec![1usize]]);
        for i in 1..n {
            let (mut rc, mut r1, mut r2) = (vec![0usize; i + 1], vec![0usize; i + 1], vec![0usize; i + 1]);
            for j in 0..=i {
                if j > 0 {
                    rc[j] += c[i - 1][j - 1];
                    r1[j] += s1[i - 1][j - 1];
                    r2[j] += s2[i - 1][j - 1];
                }
                if j < i {
                    rc[j] += c[i - 1][j];
                    r1[j] += s1[i - 1][j] * (p - i + 1);
                    r2[j] += s2[i - 1][j] * j;
                }
                rc[j] %= p;
                r1[j] %= p;
                r2[j] %= p;
            }
            c.push(rc);
            s1.push(r1);
            s2.push(r2);
        }
        Self {
            p,
            memo_c: c,
            memo_s1: s1,
            memo_s2: s2,
        }
    }

    /// C(n, k) mod p。
    pub fn c(&self, mut n: usize, mut k: usize) -> usize {
        if k > n {
            return 0;
        }
        let p = self.p;
        let mut res = 1;
        while n > 0 {
            let (i, j) = (((n % p)), ((k % p)));
            if j > i {
                return 0;
            }
            res = res * self.memo_c[i][j] % p;
            n /= p;
            k /= p;
        }
        res
    }

    /// 符号つきの第1種スターリング数 s(n, k) mod p。
    pub fn s1(&self, n: usize, k: usize) -> usize {
        if k > n {
            return 0;
        }
        let p = self.p;
        let (i, j) = (n / p, n % p);
        if i > k {
            return 0;
        }
        let (mut a, mut b) = ((k - i) / (p - 1), (k - i) % (p - 1));
        if b == 0 && j > 0 {
            if a == 0 {
                return 0;
            }
            b += p - 1;
            a -= 1;
        }
        if i < a || b > j {
            return 0;
        }
        let res = self.c(i, a) * self.memo_s1[j][b] % p;
        if (i + a) % 2 == 1 && res != 0 { p - res } else { res }
    }

    /// 第2種スターリング数 S(n, k) mod p。
    pub fn s2(&self, n: usize, k: usize) -> usize {
        if k > n {
            return 0;
        }
        if n == 0 {
            return 1;
        }
        let p = self.p;
        let (i, j) = (k / p, k % p);
        if n < i {
            return 0;
        }
        let mut a = (n - i) / (p - 1);
        let mut b = (n - i) - (p - 1) * a;
        if b == 0 {
            if a == 0 {
                return 0;
            }
            b += p - 1;
            a -= 1;
        }
        if j > b {
            return 0;
        }
        if b < p - 1 {
            return self.c(a, i) * self.memo_s2[b][j] % p;
        }
        if j == 0 {
            return if i == 0 { 0 } else { self.c(a, i - 1) };
        }
        self.c(a, i) * self.memo_s2[p - 1][j] % p
    }
}
// endregion

// region: DeBruijn
/// 長さ 2^n の 0/1 列で、巡回的に見た長さ n の部分列に 2^n 通りが全部 1 回ずつ現れるもの(de Bruijn 列)。
pub fn de_bruijn(n: usize) -> Vec<u8> {
    fn dfs(t: usize, p: usize, n: usize, a: &mut [u8], ans: &mut Vec<u8>) {
        if t > n {
            if n % p == 0 {
                ans.extend_from_slice(&a[1..=p]);
            }
            return;
        }
        a[t] = a[t - p];
        dfs(t + 1, p, n, a, ans);
        for j in a[t - p] + 1..2 {
            a[t] = j;
            dfs(t + 1, t, n, a, ans);
        }
    }
    let mut ans = Vec::with_capacity(1 << n);
    dfs(1, 1, n, &mut vec![0; 2 * n + 2], &mut ans);
    ans
}
// endregion

// region: GrayCode
/// 0, ..., 2^log - 1 を、隣どうしが 1 bit だけ違うように並べたもの(グレイコード)。
pub fn gray_code(log: usize) -> Vec<usize> {
    (0..1usize << log).map(|v| v ^ (v >> 1)).collect()
}
// endregion

// region: HarmonicNumber
/// 調和数 H_n = 1 + 1/2 + ... + 1/n。n >= 1000 では漸近展開を使う(誤差 $O(n^{-6})$)。
pub fn harmonic_number(n: usize) -> f64 {
    let n = n as u64;
    if n < 1000 {
        return (1..=n).map(|i| 1.0 / i as f64).sum();
    }
    let x = n as f64;
    // f64::consts::EULER_GAMMA は AtCoder の Rust 1.89 に無いので直書きする
    #[allow(clippy::approx_constant)]
    const GAMMA: f64 = 0.577_215_664_901_532_9;
    x.ln() + GAMMA + 0.5 / x - 1.0 / 12.0 / x / x + 1.0 / 120.0 / x / x / x / x
}
// endregion

#[cfg(test)]
mod tests {
    #[test]
    fn surjection_matches_inclusion_exclusion() {
        type Mint = StaticModInt<ac_library::Mod998244353>;
        let naive = |n: u64, k: usize| {
            // Σ (-1)^i C(k, i) (k - i)^n
            let mut c = Mint::new(1);
            let mut sum = Mint::new(0);
            for i in 0..=k {
                let term = c * Mint::new(k - i).pow(n);
                sum += if i % 2 == 0 { term } else { -term };
                c = c * Mint::new(k - i) / Mint::new(i + 1);
            }
            sum
        };
        let table = surjection_2d::<ac_library::Mod998244353>(12, 9);
        for n in 0..=12usize {
            let by_n = surjection_n::<ac_library::Mod998244353>(n, 9);
            for k in 0..=9usize {
                assert_eq!(by_n[k], naive(n as u64, k), "{n} {k}");
                if k < table[n].len() {
                    assert_eq!(table[n][k], naive(n as u64, k));
                } else {
                    assert_eq!(naive(n as u64, k), Mint::new(0));
                }
            }
        }
        for k in 0..=9usize {
            let by_k = surjection_k::<ac_library::Mod998244353>(k, 12);
            for n in 0..=12usize {
                assert_eq!(by_k[n], naive(n as u64, k), "{n} {k}");
            }
        }
    }

    use super::*;
    use ac_library::modint::ButterflyCache;
    use ac_library::{Mod998244353 as M, ModInt998244353 as Mint};
    use std::cell::RefCell;
    use std::thread::LocalKey;

    macro_rules! small_mod {
        ($name:ident, $p:expr) => {
            #[derive(Copy, Clone, Eq, PartialEq)]
            enum $name {}
            impl Modulus for $name {
                const VALUE: u32 = $p;
                const HINT_VALUE_IS_PRIME: bool = true;
                fn butterfly_cache() -> &'static LocalKey<RefCell<Option<ButterflyCache<Self>>>> {
                    thread_local! {
                        static CACHE: RefCell<Option<ButterflyCache<$name>>> = RefCell::default();
                    }
                    &CACHE
                }
            }
        };
    }
    small_mod!(Mod2, 2);
    small_mod!(Mod13, 13);
    small_mod!(Mod101, 101);

    fn vals(v: &[Mint]) -> Vec<u32> {
        v.iter().map(|x| x.val()).collect()
    }

    #[test]
    fn bell() {
        assert_eq!(vals(&bell_number::<M>(7)), vec![1, 1, 2, 5, 15, 52, 203, 877]);
        let s2 = stirling_number_2_2d::<M>(50, 50);
        let b = bell_number::<M>(50);
        for n in 0..=50 {
            assert_eq!(b[n], s2[n].iter().copied().sum::<Mint>());
        }
        fn check<P: Modulus>() {
            let p = P::VALUE as usize;
            // ベルの三角形を mod p で
            let n = 300;
            let mut row = vec![1usize];
            let mut want = vec![1usize];
            for _ in 0..n {
                let mut nx = vec![*row.last().unwrap()];
                for &x in &row {
                    nx.push((nx.last().unwrap() + x) % p);
                }
                want.push(nx[0]);
                row = nx;
            }
            for i in 0..=n {
                assert_eq!(bell_number_large::<P>(i).val() as usize, want[i] % p, "{p} {i}");
            }
        }
        check::<Mod2>();
        check::<Mod13>();
        check::<Mod101>();
    }

    #[test]
    fn small_ones() {
        let mut binom = Binomial::<StaticModInt<M>>::new(0);
        // カタラン数の母関数の冪
        let n = 12;
        let mut cat = vec![Mint::new(0); n + 1];
        cat[0] = Mint::new(1);
        for i in 0..n {
            cat[i + 1] = (0..=i).map(|j| cat[j] * cat[i - j]).sum();
        }
        let mut pw = vec![Mint::new(0); n + 1];
        pw[0] = Mint::new(1);
        for e in 0..6 {
            for i in 0..=n {
                assert_eq!(catalan_convolution(e, i as i64, &mut binom), pw[i]);
            }
            pw = (0..=n).map(|i| (0..=i).map(|j| pw[j] * cat[i - j]).sum()).collect();
        }
        // オイラリアン数
        let e2 = eulerian_number_2d::<M>(20, 20);
        assert_eq!(vals(&e2[3][..4]), vec![0, 1, 4, 1]);
        for d in 0..=20 {
            assert_eq!(eulerian_number_n::<M>(d), e2[d][..=d].to_vec());
        }
        // フィボナッチ
        let (mut a, mut b) = (Mint::new(0), Mint::new(1));
        for i in 0..200 {
            assert_eq!(fibonacci::<M>(i), a);
            (a, b) = (b, a + b);
        }
        // 分割数
        assert_eq!(
            vals(&partition_number::<M>(10)),
            vec![1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42]
        );
        let p2 = partition_number_2d::<M>(60, 60);
        let p1 = partition_number::<M>(60);
        for i in 0..=60 {
            assert_eq!(p1[i], p2[i].iter().copied().sum::<Mint>());
        }
        assert_eq!(vals(&indecomposable_permutations::<M>(5)), vec![0, 1, 1, 3, 13, 71]);
        // ζ(2) = π^2 / 6, ζ(4) = π^4 / 90, ζ(6) = π^6 / 945
        let z = riemann_zeta_even::<M>(9);
        for (i, d) in [(2usize, 6u32), (4, 90), (6, 945), (8, 9450)] {
            assert_eq!(z[i], Mint::new(d).inv());
            assert_eq!(single_riemann_zeta_even::<M>(i), z[i]);
        }
        assert!(z[0].val() == 0 && z[1].val() == 0 && z[3].val() == 0);
    }

    #[test]
    fn narayana() {
        let mut binom = Binomial::<StaticModInt<M>>::new(0);
        for a in 0..7i64 {
            for b in 0..7i64 {
                // 全部の経路を作って、曲がる回数ごとに数える
                let mut cnt = vec![0u32; 20];
                let len = (a + b) as u32;
                for mask in 0u32..1 << len {
                    if mask.count_ones() as i64 != b {
                        continue;
                    }
                    let (mut x, mut y, mut ok, mut turn) = (0i64, 0i64, true, 0);
                    for i in 0..len {
                        if mask & (1 << i) != 0 {
                            y += 1;
                        } else {
                            x += 1;
                        }
                        ok &= y <= x;
                        if i > 0 && (mask & (1 << i) != 0) != (mask & (1 << (i - 1)) != 0) {
                            turn += 1;
                        }
                    }
                    if ok {
                        cnt[turn] += 1;
                    }
                }
                for k in 0..20 {
                    let want = if a < b { 0 } else { cnt[k as usize] };
                    assert_eq!(narayana_number(a, b, k, &mut binom).val(), want, "{a} {b} {k}");
                }
            }
        }
    }

    #[test]
    fn stirling() {
        let n = 40;
        for sgn in [false, true] {
            let t = stirling_number_1_2d::<M>(n, n, sgn);
            for i in 0..=n {
                assert_eq!(stirling_number_1_n::<M>(i, sgn), t[i][..=i].to_vec());
                let col: Vec<Mint> = (0..=n).map(|j| t[j][i]).collect();
                assert_eq!(stirling_number_1_k::<M>(i, n, sgn), col);
            }
        }
        assert_eq!(vals(&stirling_number_1_2d::<M>(4, 4, false)[4]), vec![0, 6, 11, 6, 1]);
        for big_n in [0u64, 1, 5, 30, 1_000_000_007] {
            let k = 12;
            let got = stirling_number_1_suffix::<M>(big_n as usize, k);
            if big_n <= 30 {
                let mut f = vec![Mint::new(1)];
                for i in 0..big_n {
                    f = convolution(&f, &[Mint::new(1), Mint::new(i)]);
                }
                f.resize(k + 1, Mint::new(0));
                assert_eq!(got, f);
            } else {
                // 1次の係数は 0 + 1 + ... + (n - 1)
                assert_eq!(got[1], Mint::new(big_n) * Mint::new(big_n - 1) / Mint::new(2));
            }
        }
        let t = stirling_number_2_2d::<M>(n, n);
        assert_eq!(
            vals(&t[4]),
            [0, 1, 7, 6, 1]
                .iter()
                .chain([0; 36].iter())
                .copied()
                .collect::<Vec<u32>>()
        );
        for i in 0..=n {
            assert_eq!(stirling_number_2_n::<M>(i, n), t[i]);
            let col: Vec<Mint> = (0..=n).map(|j| t[j][i]).collect();
            assert_eq!(stirling_number_2_k::<M>(i, n), col);
        }
    }

    #[test]
    fn stirling_query() {
        for p in [2u64, 3, 5, 7, 11] {
            let q = StirlingNumberQuery::new((p) as usize);
            let n = 80usize;
            let (mut c, mut s1, mut s2) = (
                vec![vec![0u64; n + 1]; n + 1],
                vec![vec![0u64; n + 1]; n + 1],
                vec![vec![0u64; n + 1]; n + 1],
            );
            c[0][0] = 1;
            s1[0][0] = 1;
            s2[0][0] = 1;
            for i in 1..=n {
                for j in 0..=i {
                    let up = if j > 0 {
                        (c[i - 1][j - 1], s1[i - 1][j - 1], s2[i - 1][j - 1])
                    } else {
                        (0, 0, 0)
                    };
                    c[i][j] = (up.0 + c[i - 1][j]) % p;
                    // s(n, k) = s(n-1, k-1) - (n-1) s(n-1, k)
                    s1[i][j] = (up.1 + s1[i - 1][j] * (p - (i as u64 - 1) % p)) % p;
                    s2[i][j] = (up.2 + s2[i - 1][j] * j as u64) % p;
                }
            }
            for i in 0..=n {
                for j in 0..=n {
                    assert_eq!(q.c(i, j), c[i][j] as usize, "C {p} {i} {j}");
                    assert_eq!(q.s1(i, j), s1[i][j] as usize, "s1 {p} {i} {j}");
                    assert_eq!(q.s2(i, j), s2[i][j] as usize, "S2 {p} {i} {j}");
                }
            }
        }
    }

    #[test]
    fn misc() {
        for n in 1..=10 {
            let s = de_bruijn(n);
            assert_eq!(s.len(), 1 << n);
            let mut seen = vec![false; 1 << n];
            for i in 0..s.len() {
                let w = (0..n).fold(0usize, |acc, j| acc << 1 | s[(i + j) % s.len()] as usize);
                assert!(!seen[w]);
                seen[w] = true;
            }
        }
        for log in 0..10 {
            let g = gray_code(log);
            let mut sorted = g.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..1 << log).collect::<Vec<_>>());
            assert!(g.windows(2).all(|w| (w[0] ^ w[1]).count_ones() == 1));
        }
        let mut h = 0.0;
        for n in 1..=200000u64 {
            h += 1.0 / n as f64;
            if n % 997 == 0 || n < 1100 {
                assert!((harmonic_number(n as usize) - h).abs() < 1e-10, "{n}");
            }
        }
    }
}
