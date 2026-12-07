//! 移植元: https://maspypy.github.io/library/ds/offline_query/static_monoid_products.hpp

use ac_library::Monoid;

// region: StaticMonoidProducts
/// 区間 [l, r) の積をオフラインでまとめて求める。前計算の表を持たないので、
/// 演算が重い(行列など)ときや、メモリを O(N) に抑えたいときに使う。
/// 長い区間は「l と r-1 の最上位の違うビット」で決まる分割点 m ごとに、m から左右へ累積積を作る。
pub fn static_monoid_products<M: Monoid>(a: &[M::S], query: &[(usize, usize)]) -> Vec<M::S> {
    let n = a.len();
    let mut res = vec![M::identity(); query.len()];
    let mut ids = vec![vec![]; n];
    for (q, &(l, r)) in query.iter().enumerate() {
        if r <= l + 16 {
            res[q] = a[l..r].iter().fold(M::identity(), |s, x| M::binary_operation(&s, x));
        } else {
            let k = (l ^ (r - 1)).ilog2();
            ids[(r - 1) >> k << k].push(q);
        }
    }
    let mut dp = vec![M::identity(); n + 1];
    for (m, ids) in ids.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
        let lo = ids.iter().map(|&q| query[q].0).min().unwrap();
        let hi = ids.iter().map(|&q| query[q].1).max().unwrap();
        dp[m] = M::identity();
        for i in (lo..m).rev() {
            dp[i] = M::binary_operation(&a[i], &dp[i + 1]);
        }
        for i in m..hi {
            dp[i + 1] = M::binary_operation(&dp[i], &a[i]);
        }
        for &q in ids {
            let (l, r) = query[q];
            res[q] = M::binary_operation(&dp[l], &dp[r]);
        }
    }
    res
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Monoid;

    /// 文字列の連結(非可換)
    struct Concat;
    impl Monoid for Concat {
        type S = String;
        fn identity() -> String {
            String::new()
        }
        fn binary_operation(a: &String, b: &String) -> String {
            a.clone() + b
        }
    }

    #[test]
    fn naive() {
        for n in [0, 1, 20, 100] {
            let a: Vec<String> = (0..n).map(|_| ((b'a' + rng(26) as u8) as char).to_string()).collect();
            let qs: Vec<(usize, usize)> = (0..200)
                .map(|_| {
                    let (x, y) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
                    (x.min(y), x.max(y))
                })
                .collect();
            let res = static_monoid_products::<Concat>(&a, &qs);
            for (k, &(l, r)) in qs.iter().enumerate() {
                assert_eq!(res[k], a[l..r].concat());
            }
        }
    }
}
