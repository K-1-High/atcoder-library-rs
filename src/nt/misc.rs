//! 移植元: https://maspypy.github.io/library/nt/ の
//! all_lcm, coprime_factorization, digit_frequency, digit_sum, discrete_log, factor_interval,
//! find_coprime_pair, pell_equation, pythagorean_triple, EGZ

use crate::ds::bit_array::BitArray;
use crate::nt::prime::{factor, prime_table, spf_table};
use ac_library::{Modulus, Monoid, StaticModInt};
use rustc_hash::{FxHashMap, FxHashSet};

// region: AllLcm requires=Factor,PrimeTable
/// 全部の最小公倍数を mod で。素因数ごとに指数の最大を取る。
/// `use_spf = true` なら最小素因数の表(最大値までの長さ)で分解する。
pub fn all_lcm<M: Modulus>(a: &[u64], use_spf: bool) -> StaticModInt<M> {
    let mut mp: FxHashMap<u64, u32> = FxHashMap::default();
    let spf = if use_spf {
        spf_table(a.iter().copied().max().unwrap_or(1) as usize)
    } else {
        Vec::new()
    };
    for &n in a {
        if use_spf {
            let mut n = n as usize;
            while n > 1 {
                let p = spf[n];
                let mut e = 0;
                while n % p == 0 {
                    n /= p;
                    e += 1;
                }
                let x = mp.entry(p as u64).or_insert(0);
                *x = (*x).max(e);
            }
        } else {
            for (p, e) in factor(n as usize) {
                let x = mp.entry(p as u64).or_insert(0);
                *x = (*x).max(e as u32);
            }
        }
    }
    mp.into_iter()
        .map(|(p, e)| StaticModInt::<M>::new(p).pow(e as u64))
        .product()
}
// endregion

// region: CoprimeFactorization
/// 素因数分解をせずに、互いに素な数 b_1, ..., b_k を作って、各 n_i を b_j の冪の積で表す。
/// 返り値は (基底(昇順), 各 n_i の [(基底の番号, 指数)])。$O(N^2 \log A)$ 程度。
/// https://codeforces.com/blog/entry/108053
pub fn coprime_factorization(nums: &[u64]) -> (Vec<u64>, Vec<Vec<(usize, u32)>>) {
    use num::integer::gcd;
    let mut basis: Vec<u64> = Vec::new();
    for &val in nums {
        let mut val = val;
        let mut new_basis = Vec::new();
        for &x in &basis {
            if val == 1 {
                new_basis.push(x);
                continue;
            }
            // val と x を、互いに素になるまで公約数で割り分ける
            let mut dat = vec![val, x];
            let mut p = 1;
            while p < dat.len() {
                for i in 0..p {
                    loop {
                        if dat[p] > 1 && dat[i] % dat[p] == 0 {
                            dat[i] /= dat[p];
                        } else if dat[i] > 1 && dat[p] % dat[i] == 0 {
                            dat[p] /= dat[i];
                        } else {
                            break;
                        }
                    }
                    let g = gcd(dat[i], dat[p]);
                    if g == 1 || g == dat[i] || g == dat[p] {
                        continue;
                    }
                    dat[i] /= g;
                    dat[p] /= g;
                    dat.push(g);
                }
                p += 1;
            }
            val = dat[0];
            new_basis.extend(dat[1..].iter().filter(|&&d| d != 1));
        }
        if val > 1 {
            new_basis.push(val);
        }
        basis = new_basis;
    }
    basis.sort_unstable();
    let res = nums
        .iter()
        .map(|&n| {
            let mut x = n;
            let mut row = Vec::new();
            for (j, &b) in basis.iter().enumerate() {
                let mut e = 0;
                while x % b == 0 {
                    x /= b;
                    e += 1;
                }
                if e > 0 {
                    row.push((j, e));
                }
            }
            row
        })
        .collect();
    (basis, res)
}
// endregion

// region: DigitFrequency
/// 1 以上 N 未満(`include_n` なら N 以下)の整数を K 進法で書いたとき、各数字が現れる回数。
/// N は上の桁からの数字の列 a で渡す(先頭は 0 でない)。
pub fn digit_frequency_vector<const K: usize>(a: &[usize], include_n: bool) -> [u64; K] {
    assert!(!a.is_empty() && a[0] != 0);
    let (mut dp, mut same) = ([0u64; K], [0u64; K]);
    same[a[0]] = 1;
    for d in dp.iter_mut().take(a[0]).skip(1) {
        *d = 1;
    }
    let mut lo_cnt: u64 = dp.iter().sum();
    for &d in &a[1..] {
        let mut newdp = [0u64; K];
        for k in 0..K {
            newdp[k] = dp[k] * K as u64 + lo_cnt + same[k] * d as u64 + (k < d) as u64 + (k > 0) as u64;
        }
        lo_cnt = lo_cnt * K as u64 + d as u64 + (K as u64 - 1);
        dp = newdp;
        same[d] += 1;
    }
    if include_n {
        for k in 0..K {
            dp[k] += same[k];
        }
    }
    dp
}

/// l 以上 r 未満の整数を K 進法で書いたとき、各数字が現れる回数。0 は桁を持たないものとして数えない。
pub fn digit_frequency<const K: usize>(l: u64, r: u64) -> [u64; K] {
    let f = |mut n: u64| -> [u64; K] {
        if n == 0 {
            return [0; K];
        }
        let mut a = Vec::new();
        while n > 0 {
            a.push((n % K as u64) as usize);
            n /= K as u64;
        }
        a.reverse();
        digit_frequency_vector::<K>(&a, false)
    };
    let (a, b) = (f(r), f(l));
    std::array::from_fn(|k| a[k] - b[k])
}
// endregion

// region: DigitSum
/// 10 進法の桁和。
pub fn digit_sum(x: usize) -> usize {
    let mut x = x as u64;
    let mut res = 0;
    while x > 0 {
        res += (x % 10) as u32;
        x /= 10;
    }
    res as usize
}
// endregion

// region: DiscreteLog
/// モノイドの元 x が集合の元に作用するとき、x^n s = t となる最小の n ∈ [lb, ub) を求める。なければ `None`。
/// `act(s, x)` が作用、`hash` は集合の元を整数に写す(同じ元は同じ値、違う元はなるべく違う値)。
/// baby-step giant-step で、作用とモノイドの積が $O(\sqrt{ub - lb})$ 回。
pub fn discrete_log_acted<M: Monoid, S: Clone>(
    x: &M::S,
    s: S,
    t: S,
    act: impl Fn(&S, &M::S) -> S,
    hash: impl Fn(&S) -> u64,
    lb: u64,
    ub: u64,
) -> Option<u64> {
    if lb >= ub {
        return None;
    }
    let xpow = |mut n: u64| -> M::S {
        let (mut p, mut res) = (x.clone(), M::identity());
        while n > 0 {
            if n & 1 == 1 {
                res = M::binary_operation(&res, &p);
            }
            p = M::binary_operation(&p, &p);
            n /= 2;
        }
        res
    };
    let ht = hash(&t);
    let mut s = act(&s, &xpow(lb));
    let k = ((ub - lb) as f64).sqrt() as u64 + 1;
    let mut mp: FxHashSet<u64> = FxHashSet::default();
    let mut t = t;
    for _ in 0..k {
        t = act(&t, x);
        mp.insert(hash(&t));
    }
    let y = xpow(k);
    let mut failed = false;
    for i in 0..=k {
        let s1 = act(&s, &y);
        if mp.contains(&hash(&s1)) {
            for j in 0..k {
                if hash(&s) == ht {
                    let ans = i * k + j + lb;
                    return (ans < ub).then_some(ans);
                }
                s = act(&s, x);
            }
            // 周期に入る前の部分で 1 回だけ空振りしうる
            if failed {
                return None;
            }
            failed = true;
        }
        s = s1;
    }
    None
}

/// モノイドの中で a^n = b となる最小の n ∈ [lb, ub)。
pub fn discrete_log_monoid<M: Monoid>(a: &M::S, b: M::S, hash: impl Fn(&M::S) -> u64, lb: u64, ub: u64) -> Option<u64> {
    discrete_log_acted::<M, M::S>(a, M::identity(), b, |s, x| M::binary_operation(s, x), hash, lb, ub)
}
// endregion

// region: FactorInterval requires=PrimeTable
/// l <= n < r の全部の n を同時に素因数分解する(区間篩)。n が p で割り切れる回数だけ f(n, p) を呼ぶ。
pub fn factor_interval(l: u64, r: u64, mut f: impl FnMut(u64, u64)) {
    assert!(1 <= l && l <= r);
    let n = (r - l) as usize;
    let mut a: Vec<u64> = (l..r).collect();
    for p in prime_table(r.isqrt() as usize + 1) {
        let p = p as u64;
        let mut pp = 1u64;
        while pp <= r / p {
            pp *= p;
            let mut s = l.div_ceil(pp) * pp;
            while s < r {
                f(s, p);
                a[(s - l) as usize] /= p;
                s += pp;
            }
        }
    }
    for i in 0..n {
        if a[i] > 1 {
            f(l + i as u64, a[i]);
        }
    }
}
// endregion

// region: FindCoprimePair requires=BitArray,PrimeTable
/// 列 A の中から、A[i] と互いに素な A[j] を列挙する(削除つき)。
/// 20 以下の素数は部分集合ごとに、`THRESH` 個以上の倍数を持つ素数は素数ごとに「倍数でない添字」のビット列を持つ。
/// https://codeforces.com/contest/1148/problem/G
pub struct FindCoprimePair<const THRESH: usize> {
    n: usize,
    a: Vec<usize>,
    spf: Vec<usize>,
    // 素数 p >= 23 の倍数である添字を、p ごとにつないだ列
    s: Vec<usize>,
    ptr: Vec<usize>,
    bidx: Vec<Option<usize>>,
    dat: Vec<BitArray>,
    remain: BitArray,
}

impl<const THRESH: usize> FindCoprimePair<THRESH> {
    // 20 以下の素数の積
    const PROD: usize = 9699690;

    /// a[i] >= 1。
    pub fn new(a: &[usize]) -> Self {
        let n = a.len();
        let ma = a.iter().copied().max().unwrap_or(1);
        let spf = spf_table(ma);
        // 値ごとの添字の一覧
        let mut ptr1 = vec![0usize; ma + 2];
        for &x in a {
            ptr1[x + 1] += 1;
        }
        for i in 0..=ma {
            ptr1[i + 1] += ptr1[i];
        }
        let mut ids = vec![0usize; n];
        let mut pos = ptr1.clone();
        for (i, &x) in a.iter().enumerate() {
            ids[pos[x]] = i;
            pos[x] += 1;
        }
        let mut s = Vec::new();
        let mut ptr = vec![0usize; ma + 2];
        for p in 23..=ma {
            if spf[p] != p {
                continue;
            }
            ptr[p] = s.len();
            for m in (p..=ma).step_by(p) {
                s.extend_from_slice(&ids[ptr1[m]..ptr1[m + 1]]);
            }
            ptr[p + 1] = s.len();
        }
        let mut bidx = vec![None; ma + 1];
        let mut dat = Vec::new();
        let prime = [2usize, 3, 5, 7, 11, 13, 17, 19];
        let mut tmp = vec![BitArray::new(n, true); 1 << 8];
        for i in 0..8 {
            let mut bs = BitArray::new(n, true);
            for j in 0..n {
                if a[j] % prime[i] == 0 {
                    bs.set(j, false);
                }
            }
            for t in 0..1 << i {
                let mut x = tmp[t].clone();
                x.and_with(&bs);
                tmp[t | 1 << i] = x;
            }
        }
        for (t, bs) in tmp.into_iter().enumerate() {
            let prd: usize = (0..8).filter(|&i| t & (1 << i) != 0).map(|i| prime[i]).product();
            if prd <= ma {
                bidx[prd] = Some(dat.len());
                dat.push(bs);
            }
        }
        for p in 23..=ma {
            if spf[p] != p || ptr[p + 1] - ptr[p] < THRESH {
                continue;
            }
            let mut bs = BitArray::new(n, true);
            for &i in &s[ptr[p]..ptr[p + 1]] {
                bs.set(i, false);
            }
            bidx[p] = Some(dat.len());
            dat.push(bs);
        }
        Self {
            n,
            a: a.to_vec(),
            spf,
            s,
            ptr,
            bidx,
            dat,
            remain: BitArray::new(n, true),
        }
    }

    /// 添字 i を、以後の列挙に出ないようにする。
    pub fn remove(&mut self, i: usize) {
        self.remain.set(i, false);
    }

    /// 残っている添字 j のうち gcd(a[i], a[j]) = 1 であるものを昇順に f へ渡す(a[i] = 1 なら i 自身も出る)。
    pub fn enumerate_all(&self, i: usize, mut f: impl FnMut(usize)) {
        let d = num::integer::gcd(self.a[i], Self::PROD);
        let mut x = self.remain.clone();
        x.and_with(&self.dat[self.bidx[d].unwrap()]);
        let mut v = self.a[i];
        while v > 1 {
            let p = self.spf[v];
            while v % p == 0 {
                v /= p;
            }
            if p < 20 {
                continue;
            }
            match self.bidx[p] {
                None => {
                    for &k in &self.s[self.ptr[p]..self.ptr[p + 1]] {
                        x.set(k, false);
                    }
                }
                Some(b) => x.and_with(&self.dat[b]),
            }
        }
        for j in x.ones(0, self.n) {
            f(j);
        }
    }
}
// endregion

// region: PellEquation
/// ペル方程式 x^2 - D y^2 = 1(`rhs_equal_one = false` なら ±1)の、x が最小の正の解 (x, y)。
/// D が平方数のとき、`lim_x` を超えるときは `None`。連分数展開を Stern-Brocot 木の上でたどる。$O(\log(\text{答え}))$。
/// 途中で x^2 を計算するので、解が 10^18 を超えうるなら `lim_x` をつける(D = 277 の最小解は約 1.6 × 10^20)。
pub fn pell_equation(d: u64, rhs_equal_one: bool, lim_x: Option<i128>) -> Option<(i128, i128)> {
    assert!(d > 0);
    let dd = d as i128;
    let x0 = d.isqrt() as i128;
    if x0 * x0 == dd {
        return None;
    }
    let f = |x: i128, y: i128| x * x - y * y * dd;
    // (a, b) に (c, d) を、check が成り立つかぎり足す(回数は倍々に探す)
    fn go(check: &dyn Fn(i128, i128) -> bool, lim: Option<i128>, a: &mut i128, b: &mut i128, c: i128, d: i128) {
        if lim.is_some_and(|l| *a + c > l) {
            return;
        }
        if check(*a + c, *b + d) {
            go(check, lim, a, b, c + c, d + d);
        }
        if check(*a + c, *b + d) {
            *a += c;
            *b += d;
        }
    }
    let (mut a, mut b, mut c, mut e) = (x0, 1i128, x0 + 1, 1i128);
    // 元の実装は上限を探索の打ち切りにだけ使い、見つけた解が上限を超えていても返す。ここでは返す前に比べる
    let within = |x: i128| lim_x.is_none_or(|l| x <= l);
    if !rhs_equal_one && f(a, b) == -1 {
        return within(a).then_some((a, b));
    }
    if f(c, e) == 1 {
        return within(c).then_some((c, e));
    }
    loop {
        go(&|x, y| f(x, y) < 0, lim_x, &mut a, &mut b, c, e);
        if !rhs_equal_one && f(a, b) == -1 {
            return within(a).then_some((a, b));
        }
        go(&|x, y| f(x, y) > 0, lim_x, &mut c, &mut e, a, b);
        if f(c, e) == 1 {
            return within(c).then_some((c, e));
        }
        if lim_x.is_some_and(|l| a + c > l) {
            return None;
        }
    }
}
// endregion

// region: PythagoreanTriple
/// a^2 + b^2 = c^2、a < b、c <= lim の組を f(a, b, c) に渡す。`COPRIME_ONLY` なら原始的な組だけ。
/// (3, 4, 5) から 3 つの行列で木をたどる。原始的な組は 1 回ずつ出る。$O(\text{個数})$。
pub fn enumerate_pythagorean_triple<const COPRIME_ONLY: bool>(lim: i64, mut f: impl FnMut(i64, i64, i64)) {
    let mut que = Vec::new();
    if 5 <= lim {
        que.push((3i64, 4i64, 5i64));
    }
    while let Some((a, b, c)) = que.pop() {
        for (x, y, z) in [
            (a - 2 * b + 2 * c, 2 * a - b + 2 * c, 2 * a - 2 * b + 3 * c),
            (a + 2 * b + 2 * c, 2 * a + b + 2 * c, 2 * a + 2 * b + 3 * c),
            (-a + 2 * b + 2 * c, -2 * a + b + 2 * c, -2 * a + 2 * b + 3 * c),
        ] {
            if z <= lim {
                que.push((x, y, z));
            }
        }
        let (lo, hi) = (a.min(b), a.max(b));
        if COPRIME_ONLY {
            f(lo, hi, c);
        } else {
            let (mut x, mut y, mut z) = (lo, hi, c);
            while z <= lim {
                f(x, y, z);
                x += lo;
                y += hi;
                z += c;
            }
        }
    }
}
// endregion

// region: Egz
fn egz_pow(mut a: u64, mut n: u64, m: u64) -> u64 {
    let mut res = 1 % m;
    a %= m;
    while n > 0 {
        if n & 1 == 1 {
            res = res * a % m;
        }
        a = a * a % m;
        n >>= 1;
    }
    res
}

// 素数 p について、2p - 1 個から和が p の倍数になる p 個を選ぶ
fn egz_prime(p: usize, a: &[i64]) -> Vec<usize> {
    assert_eq!(a.len(), 2 * p - 1);
    let mut ids: Vec<Vec<usize>> = vec![Vec::new(); p];
    for (i, &x) in a.iter().enumerate() {
        ids[x.rem_euclid(p as i64) as usize].push(i);
    }
    // 余りの昇順に並べた列
    let mut b: Vec<usize> = (0..p).flat_map(|x| std::iter::repeat(x).take(ids[x].len())).collect();
    if let Some(i) = (0..p).find(|&i| b[i] == b[i + p - 1]) {
        b = b[i..i + p].to_vec();
    } else {
        // 先頭 p 個から始め、b[i] を b[i + p] に替える(差 d_i != 0)ことで作れる和を広げていく(Cauchy-Davenport)
        let mut t = (0..p).fold(0, |t, i| (t + p - b[i]) % p);
        let mut par: Vec<Option<usize>> = vec![None; p];
        for i in 0..p - 1 {
            if t == 0 || par[t].is_some() {
                break;
            }
            let d = b[i + p] - b[i];
            let (mut l, mut r) = (0usize, (egz_pow(d as u64, p as u64 - 2, p as u64) as usize) * t % p);
            while l + 1 < r {
                let m = (l + r) / 2;
                let v = m * d % p;
                if v == 0 || par[v].is_some() {
                    l = m;
                } else {
                    r = m;
                }
            }
            par[r * d % p] = Some(i);
        }
        while t != 0 {
            let i = par[t].unwrap();
            let d = b[i + p] - b[i];
            t = (t + p - d) % p;
            b[i] = b[i + p];
        }
        b.truncate(p);
    }
    let mut cnt = vec![0usize; p];
    for &x in &b {
        cnt[x] += 1;
    }
    let mut res = Vec::with_capacity(p);
    for x in 0..p {
        res.extend_from_slice(&ids[x][..cnt[x]]);
    }
    res
}

/// Erdős–Ginzburg–Ziv の定理の構成。2n - 1 個の整数から、和が n の倍数になる n 個を選ぶ(添字を返す)。
/// 素数の場合を解き、合成数は素因数で段階的に解く。
pub fn egz(n: usize, a: &[i64]) -> Vec<usize> {
    assert!(n >= 1 && a.len() == 2 * n - 1);
    if n == 1 {
        return vec![0];
    }
    let a: Vec<i64> = a.iter().map(|x| x.rem_euclid(n as i64)).collect();
    let p = (2..=n).find(|&p| n % p == 0).unwrap();
    if p == n {
        return egz_prime(n, &a);
    }
    // 和が p の倍数になる p 個の組を 2m - 1 個作り、その和 / p について再帰する
    let m = n / p;
    let (mut ids, mut yet, mut nxt_val) = (Vec::new(), Vec::new(), Vec::new());
    let mut k = 0;
    for _ in 0..2 * m - 1 {
        while yet.len() < 2 * p - 1 {
            yet.push(k);
            k += 1;
        }
        let b: Vec<i64> = yet.iter().map(|&i| a[i]).collect();
        let mut used = vec![false; 2 * p - 1];
        for i in egz_prime(p, &b) {
            used[i] = true;
        }
        let mut x = 0;
        let mut nxt = Vec::new();
        for i in 0..2 * p - 1 {
            if used[i] {
                x += a[yet[i]];
                ids.push(yet[i]);
            } else {
                nxt.push(yet[i]);
            }
        }
        yet = nxt;
        nxt_val.push(x / p as i64);
    }
    egz(m, &nxt_val)
        .into_iter()
        .flat_map(|i| ids[p * i..p * i + p].to_vec())
        .collect()
}
// endregion

// region: CountMultiplesAny
/// 1 以上 n 以下で、d のどれかで割り切れる数の個数（包除原理）。d の要素は 1 以上。
/// 部分集合の lcm が n を超えた時点で、その先は 0 個なので打ち切る。O(2^K) 以下
pub fn count_multiples_any(n: usize, d: &[usize]) -> usize {
    // i 番目以降から選ぶかを決める。l は今まで選んだ数の lcm、odd は選んだ個数が奇数か
    fn dfs(i: usize, l: usize, odd: bool, n: usize, d: &[usize], acc: &mut i128) {
        for j in i..d.len() {
            // lcm(l, d[j]) が n を超えるなら、その倍数は n 以下にない
            let nl = match (l / num::integer::gcd(l, d[j])).checked_mul(d[j]) {
                Some(x) if x <= n => x,
                _ => continue,
            };
            let c = (n / nl) as i128;
            // 選んだ個数が奇数なら足し、偶数なら引く
            if !odd {
                *acc += c
            } else {
                *acc -= c
            }
            dfs(j + 1, nl, !odd, n, d, acc);
        }
    }
    let mut acc = 0i128;
    dfs(0, 1, false, n, d, &mut acc);
    acc as usize
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353 as M, ModInt998244353 as Mint};

    use num::integer::gcd;

    #[test]
    fn lcm_and_coprime_factorization() {
        for _ in 0..1000 {
            let a: Vec<u64> = (0..rng(6)).map(|_| 1 + rng(200)).collect();
            let l = a.iter().fold(1u64, |l, &x| l / gcd(l, x) * x);
            assert_eq!(all_lcm::<M>(&a, false), Mint::new(l));
            assert_eq!(all_lcm::<M>(&a, true), Mint::new(l));

            let (basis, res) = coprime_factorization(&a);
            assert!(basis.iter().all(|&b| b > 1));
            for i in 0..basis.len() {
                for j in 0..i {
                    assert_eq!(gcd(basis[i], basis[j]), 1);
                }
            }
            for (i, row) in res.iter().enumerate() {
                assert_eq!(row.iter().map(|&(j, e)| basis[j].pow(e)).product::<u64>(), a[i]);
            }
        }
        let (basis, res) = coprime_factorization(&[21, 60, 140, 400]);
        assert_eq!(basis, vec![3, 7, 20]);
        assert_eq!(
            res,
            vec![
                vec![(0, 1), (1, 1)],
                vec![(0, 1), (2, 1)],
                vec![(1, 1), (2, 1)],
                vec![(2, 2)]
            ]
        );
    }

    #[test]
    fn digits() {
        fn brute<const K: usize>(l: u64, r: u64) -> [u64; K] {
            let mut c = [0u64; K];
            for mut x in l..r {
                while x > 0 {
                    c[(x % K as u64) as usize] += 1;
                    x /= K as u64;
                }
            }
            c
        }
        for _ in 0..500 {
            let (l, r) = (rng(3000), rng(3000));
            let (l, r) = (l.min(r), l.max(r));
            assert_eq!(digit_frequency::<10>(l, r), brute::<10>(l, r));
            assert_eq!(digit_frequency::<2>(l, r), brute::<2>(l, r));
            assert_eq!(digit_frequency::<7>(l, r), brute::<7>(l, r));
        }
        assert_eq!(digit_frequency_vector::<10>(&[1, 2], true), brute::<10>(1, 13));
        assert_eq!(digit_sum(0), 0);
        assert_eq!(digit_sum(9_999_999_999_999_999_999u64 as usize), 171);
        assert_eq!(digit_sum(1234), 10);
    }

    #[test]
    fn discrete_log() {
        // 法 MD の掛け算
        struct Mul;
        thread_local!(static MD: std::cell::Cell<u64> = const { std::cell::Cell::new(1) });
        impl Monoid for Mul {
            type S = u64;
            fn identity() -> u64 {
                1 % MD.with(|m| m.get())
            }
            fn binary_operation(a: &u64, b: &u64) -> u64 {
                a * b % MD.with(|m| m.get())
            }
        }
        for _ in 0..3000 {
            let md = 1 + rng(60);
            MD.with(|m| m.set(md));
            let (a, b) = (rng(md), rng(md));
            let (lb, ub) = (rng(10), rng(150));
            let mut want = None;
            let mut x = 1 % md;
            for n in 0..ub {
                if n >= lb && x == b {
                    want = Some(n);
                    break;
                }
                x = x * a % md;
            }
            assert_eq!(
                discrete_log_monoid::<Mul>(&a, b, |&v| v, lb, ub),
                want,
                "{md} {a} {b} {lb} {ub}"
            );
            // 作用: s に x を掛ける。s から始めて t になるまで
            let (s, t) = (rng(md), rng(md));
            let mut want = None;
            let mut x = s;
            for n in 0..ub {
                if n >= lb && x == t {
                    want = Some(n);
                    break;
                }
                x = x * a % md;
            }
            assert_eq!(
                discrete_log_acted::<Mul, u64>(&a, s, t, |s, x| s * x % md, |&v| v, lb, ub),
                want
            );
        }
    }

    #[test]
    fn interval_and_coprime_pair() {
        for _ in 0..300 {
            let l = 1 + rng(2000);
            let r = l + rng(60);
            let mut got: Vec<Vec<u64>> = vec![Vec::new(); (r - l) as usize];
            factor_interval(l, r, |n, p| got[(n - l) as usize].push(p));
            for n in l..r {
                let mut want: Vec<u64> = factor(n as usize).into_iter().flat_map(|(p, e)| vec![p as u64; e]).collect();
                want.sort_unstable();
                got[(n - l) as usize].sort_unstable();
                assert_eq!(got[(n - l) as usize], want);
            }
        }
        for _ in 0..300 {
            let n = rng(40) as usize;
            let lim = if rng(2) == 0 { 60 } else { 3000 };
            let a: Vec<usize> = (0..n).map(|_| 1 + rng(lim) as usize).collect();
            let mut alive = vec![true; n];
            // 素数ごとのビット列を使う枝と使わない枝の両方を通す
            let mut x2 = FindCoprimePair::<2>::new(&a);
            let mut x200 = FindCoprimePair::<200>::new(&a);
            for _ in 0..n {
                let i = rng(n as u64) as usize;
                let want: Vec<usize> = (0..n)
                    .filter(|&j| alive[j] && gcd(a[i] as u64, a[j] as u64) == 1)
                    .collect();
                let (mut g2, mut g200) = (Vec::new(), Vec::new());
                x2.enumerate_all(i, |j| g2.push(j));
                x200.enumerate_all(i, |j| g200.push(j));
                assert_eq!(g2, want);
                assert_eq!(g200, want);
                let k = rng(n as u64) as usize;
                alive[k] = false;
                x2.remove(k);
                x200.remove(k);
            }
        }
    }

    #[test]
    fn pell() {
        for d in 1..300u64 {
            for rhs_one in [true, false] {
                let sq = (d as f64).sqrt().round() as u64;
                // y を小さい順に試す
                let mut want = None;
                if sq * sq != d {
                    for y in 1..2_000_000i128 {
                        let v = d as i128 * y * y;
                        let ok = |t: i128| {
                            let x = (t as f64).sqrt().round() as i128;
                            (x * x == t).then_some(x)
                        };
                        if !rhs_one {
                            if let Some(x) = ok(v - 1) {
                                want = Some((x, y));
                                break;
                            }
                        }
                        if let Some(x) = ok(v + 1) {
                            want = Some((x, y));
                            break;
                        }
                    }
                }
                // 解が大きいと x^2 が i128 に入らないので、上限をつけて呼ぶ
                let big = 10i128.pow(18);
                let got = pell_equation(d, rhs_one, Some(big));
                if sq * sq == d {
                    assert_eq!(got, None);
                    continue;
                }
                let Some((x, y)) = got else {
                    assert!(want.is_none_or(|w| w.0 > big));
                    continue;
                };
                let v = x * x - d as i128 * y * y;
                assert!(v == 1 || (!rhs_one && v == -1));
                if want.is_some() {
                    assert_eq!(got, want, "{d} {rhs_one}");
                }
                // 上限つき
                assert_eq!(pell_equation(d, rhs_one, Some(x)), Some((x, y)));
                if x > 1 {
                    assert_eq!(pell_equation(d, rhs_one, Some(x - 1)), None);
                }
            }
        }
    }

    #[test]
    fn pythagorean() {
        for lim in [0i64, 4, 5, 30, 200, 1000] {
            let (mut all, mut prim) = (Vec::new(), Vec::new());
            enumerate_pythagorean_triple::<false>(lim, |a, b, c| all.push((a, b, c)));
            enumerate_pythagorean_triple::<true>(lim, |a, b, c| prim.push((a, b, c)));
            all.sort_unstable();
            prim.sort_unstable();
            let (mut w_all, mut w_prim) = (Vec::new(), Vec::new());
            for c in 1..=lim {
                for a in 1..c {
                    let b2 = c * c - a * a;
                    let b = (b2 as f64).sqrt().round() as i64;
                    if b * b == b2 && a < b {
                        w_all.push((a, b, c));
                        if gcd(a as u64, b as u64) == 1 {
                            w_prim.push((a, b, c));
                        }
                    }
                }
            }
            w_all.sort_unstable();
            w_prim.sort_unstable();
            assert_eq!(all, w_all);
            assert_eq!(prim, w_prim);
        }
    }

    #[test]
    fn egz_check() {
        for _ in 0..5000 {
            let n = 1 + rng(if rng(4) == 0 { 60 } else { 12 }) as usize;
            let a: Vec<i64> = (0..2 * n - 1)
                .map(|_| rng(if rng(2) == 0 { 3 } else { 1000 }) as i64 - 300)
                .collect();
            let ids = egz(n, &a);
            assert_eq!(ids.len(), n);
            let mut s = ids.clone();
            s.sort_unstable();
            s.dedup();
            assert_eq!(s.len(), n);
            assert_eq!(
                ids.iter().map(|&i| a[i]).sum::<i64>().rem_euclid(n as i64),
                0,
                "{n} {a:?}"
            );
        }
    }

    #[test]
    fn count_multiples_any_naive() {
        for _ in 0..3000 {
            let n = rng(2001) as usize;
            let k = rng(6) as usize + 1;
            let d: Vec<usize> = (0..k).map(|_| rng(30) as usize + 1).collect();
            let want = (1..=n).filter(|x| d.iter().any(|&y| x % y == 0)).count();
            assert_eq!(count_multiples_any(n, &d), want, "{n} {d:?}");
        }
        // lcm があふれる組: 1e9 級の素数 3 つの積は usize を超える
        let d = [999_999_937usize, 999_999_929, 999_999_893];
        let n = 1_000_000_000_000_000_000usize;
        let want = d.iter().map(|&x| n / x).sum::<usize>() - (n / (d[0] * d[1]) + n / (d[0] * d[2]) + n / (d[1] * d[2]));
        assert_eq!(count_multiples_any(n, &d), want);
    }
}
