//! 移植元: https://maspypy.github.io/library/mod/q_analogue.hpp

use super::binomial::Binomial;
use super::linear::all_inverse;
use ac_library::{Modulus, StaticModInt};

// region: QAnalogue requires=Binomial,AllInverse
/// q-類似。[n]_q = 1 + q + ... + q^{n-1} の積で作る q-階乗と q-二項係数を返す。
/// [d]_q = 0 となる最小の d があるときは、そこから先の q-二項係数を q-Lucas の定理で求める。
pub struct QAnalogue<M: Modulus> {
    lim: usize,
    d: usize,
    factorial: Vec<StaticModInt<M>>,
    ifactorial: Vec<StaticModInt<M>>,
    binom: Binomial<StaticModInt<M>>,
}

impl<M: Modulus> QAnalogue<M> {
    /// n <= lim の範囲で使える(lim は法より小さいこと)。
    pub fn new(q: StaticModInt<M>, lim: usize) -> Self {
        assert!(lim < M::VALUE as usize);
        let mut factorial = Vec::with_capacity(lim + 1);
        factorial.push(StaticModInt::<M>::raw(1));
        let mut x = StaticModInt::<M>::raw(1);
        for _ in 1..=lim {
            if x.val() == 0 {
                break;
            }
            let last = *factorial.last().unwrap();
            factorial.push(last * x);
            x = q * x + 1;
        }
        let ifactorial = all_inverse(&factorial);
        Self {
            lim,
            d: factorial.len(),
            factorial,
            ifactorial,
            binom: Binomial::new(0),
        }
    }

    /// [n]_q! 。
    pub fn fact(&self, n: usize) -> StaticModInt<M> {
        assert!(n <= self.lim);
        if n < self.d {
            self.factorial[n]
        } else {
            StaticModInt::raw(0)
        }
    }

    /// 1 / [n]_q! 。[n]_q! が 0 でない範囲で。
    pub fn fact_inv(&self, n: usize) -> StaticModInt<M> {
        assert!(n < self.d);
        self.ifactorial[n]
    }

    /// q-二項係数 [n, k]_q。
    pub fn binom(&mut self, n: usize, k: usize) -> StaticModInt<M> {
        assert!(n <= self.lim);
        if k > n {
            return StaticModInt::raw(0);
        }
        if n < self.d {
            return self.factorial[n] * self.ifactorial[k] * self.ifactorial[n - k];
        }
        let d = self.d;
        self.binom.c((n / d) as i64, (k / d) as i64) * self.binom(n % d, k % d)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::{Mod998244353 as M, ModInt998244353 as Mint};

    #[test]
    fn brute() {
        // 位数 2, 3, 7, 8 の元と、位数の大きい元
        let g = Mint::new(3);
        let mut qs = vec![Mint::new(2), Mint::new(1), Mint::new(12345)];
        for ord in [2u64, 7, 8, 17] {
            qs.push(g.pow(998244352 / ord));
        }
        for q in qs {
            let lim = 40;
            let mut qa = QAnalogue::<M>::new(q, lim);
            // [n, k] = [n-1, k-1] + q^k [n-1, k]
            let mut row = vec![Mint::new(1)];
            let mut f = Mint::new(1);
            let mut bracket = Mint::new(0);
            for n in 0..=lim {
                for k in 0..=n + 1 {
                    assert_eq!(
                        qa.binom(n, k),
                        if k <= n { row[k] } else { Mint::new(0) },
                        "{} {n} {k}",
                        q.val()
                    );
                }
                assert_eq!(qa.fact(n), f);
                if f.val() != 0 {
                    assert_eq!(qa.fact_inv(n) * f, Mint::new(1));
                }
                let mut nx = vec![Mint::new(1); n + 2];
                for k in 1..=n {
                    nx[k] = row[k - 1] + q.pow(k as u64) * row[k];
                }
                row = nx;
                bracket = bracket * q + 1;
                f *= bracket;
            }
        }
    }
}
