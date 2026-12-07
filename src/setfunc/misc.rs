//! 移植元: https://maspypy.github.io/library/setfunc/xor_submask_lower_bound.hpp
//!         https://maspypy.github.io/library/setfunc/sperner.hpp
//!         https://maspypy.github.io/library/setfunc/maxmin_partition.hpp

// region: XorSubmaskLowerBound
/// S の部分集合 t を選んで a <= (b ^ t) とするときの、b ^ t の最小値。できなければ `None`。
pub fn xor_submask_lower_bound(a: u64, b: u64, s: u64) -> Option<u64> {
    // k より上のビットだけ残すマスク
    let above = |k: u32| if k == 63 { 0 } else { !0u64 << (k + 1) };
    let mut b = b & !s;
    if a <= b {
        return Some(b);
    }
    if a > (b | s) {
        return None;
    }
    // S の外で a と b が食い違う最上位のビット
    let d = (a ^ b) & !s;
    if d == 0 {
        return Some(a);
    }
    let k = 63 - d.leading_zeros();
    if b & (1 << k) != 0 {
        return Some(b | (a & s & above(k)));
    }
    // そこでは b が負けるので、それより上の S のビットで a を上回る
    let x = s & !a & above(k);
    let k = x.trailing_zeros();
    b |= a & s & above(k);
    b |= 1 << k;
    Some(b)
}
// endregion

// region: Sperner
/// 部分集合の束 $2^{[N]}$ の対称鎖分解(Symmetric Chain Decomposition)。
/// 集合は `check(i)`(i が入っているか)で渡す。
///
/// 集合が属する鎖を返す: (鎖の最初の集合, 足していく要素の順, この集合が鎖の何番目か)。
pub fn sperner_get_chain(n: usize, check: impl Fn(usize) -> bool) -> (Vec<usize>, Vec<usize>, usize) {
    let (mut s, mut add) = (Vec::new(), Vec::new());
    let mut rk = 0;
    for i in 0..n {
        if check(i) {
            if rk == add.len() {
                add.push(i);
                rk += 1;
            } else {
                add.pop();
                s.push(i);
            }
        } else {
            add.push(i);
        }
    }
    (s, add, rk)
}

/// 鎖の中で1つ前の集合にするために取り除く要素。鎖の先頭なら `None`。
pub fn sperner_rm_element(n: usize, check: impl Fn(usize) -> bool) -> Option<usize> {
    let (mut ans, mut rk, mut length) = (None, 0, 0);
    for i in 0..n {
        if check(i) {
            if rk == length {
                ans = Some(i);
                length += 1;
                rk += 1;
            } else {
                length -= 1;
            }
        } else {
            length += 1;
        }
    }
    ans
}

/// 鎖の中で1つ次の集合にするために足す要素。鎖の末尾なら `None`。
pub fn sperner_add_element(n: usize, check: impl Fn(usize) -> bool) -> Option<usize> {
    let (mut ans, mut rk, mut length) = (None, 0, 0);
    for i in 0..n {
        if check(i) {
            if rk == length {
                length += 1;
                rk += 1;
            } else {
                length -= 1;
            }
        } else {
            if rk == length {
                ans = Some(i);
            }
            length += 1;
        }
    }
    ans.filter(|_| rk < length)
}
// endregion

// region: MaxminPartition
/// a を K 個の組に分け、組の和の最小値を最大にする。その値を返す(N < K なら 0)。$O(N 2^N)$。
/// https://codeforces.com/blog/entry/153948?#comment-1367191
pub fn maxmin_partition(k: usize, a: &[i64]) -> i64 {
    let n = a.len();
    if n < k {
        return 0;
    }
    assert!(1 <= k);
    let mut sum = vec![0i64; 1 << n];
    for i in 0..n {
        for s in 0..1 << i {
            sum[s | 1 << i] = sum[s] + a[i];
        }
    }
    let mut ans = 0;
    let full = (1usize << n) - 1;
    // dp[s] = (閉じた組の数, 作りかけの組の和) の最大
    let mut dp = vec![(0usize, 0i64); 1 << n];
    for s in 0..1 << n {
        let mut other = full ^ s;
        let (c, w) = dp[s];
        let rest = sum[other] + w;
        if c == k - 1 {
            ans = ans.max(rest);
            continue;
        }
        while other != 0 {
            let i = other.trailing_zeros() as usize;
            other &= other - 1;
            let x = w + a[i];
            // 残りを均等に割った値に届いたら、この組は閉じてよい
            let nxt = if x * (k - c) as i64 >= rest { (c + 1, 0) } else { (c, x) };
            let t = s | 1 << i;
            dp[t] = dp[t].max(nxt);
        }
    }
    ans
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn xor_submask() {
        for _ in 0..20000 {
            let (a, b, s) = (rng(64), rng(64), rng(64));
            let mut want = None;
            let mut t = s;
            loop {
                if a <= (b ^ t) && want.map_or(true, |w| (b ^ t) < w) {
                    want = Some(b ^ t);
                }
                if t == 0 {
                    break;
                }
                t = (t - 1) & s;
            }
            assert_eq!(xor_submask_lower_bound(a, b, s), want, "{} {} {}", a, b, s);
        }
        assert_eq!(xor_submask_lower_bound(1 << 63, 0, 1 << 63), Some(1 << 63));
        assert_eq!(xor_submask_lower_bound(!0, 0, !0), Some(!0));
        assert_eq!(xor_submask_lower_bound(!0, 0, !0 >> 1), None);
    }

    #[test]
    fn sperner() {
        for n in 0..=10usize {
            let mut seen = vec![false; 1 << n];
            let mut chains = 0;
            for s in 0..1usize << n {
                let chk = |i: usize| s & (1 << i) != 0;
                let (base, add, rk) = sperner_get_chain(n, chk);
                // 鎖を先頭からたどると rk 番目に s が出る
                let mut cur = base.iter().fold(0usize, |x, &i| x | 1 << i);
                assert_eq!(cur | add[..rk].iter().fold(0, |x, &i| x | 1 << i), s);
                // 対称: 先頭と末尾の大きさの和が n
                assert_eq!(2 * base.len() + add.len(), n);
                assert_eq!(sperner_rm_element(n, chk), rk.checked_sub(1).map(|r| add[r]));
                assert_eq!(sperner_add_element(n, chk), add.get(rk).copied());
                if rk == 0 {
                    chains += 1;
                    for &i in &add {
                        assert!(!seen[cur]);
                        seen[cur] = true;
                        cur |= 1 << i;
                    }
                    assert!(!seen[cur]);
                    seen[cur] = true;
                }
            }
            assert!(seen.iter().all(|&x| x));
            // 鎖の数は中央の二項係数
            let binom = (0..n / 2).fold(1usize, |c, i| c * (n - i) / (i + 1));
            assert_eq!(chains, binom);
        }
    }

    #[test]
    fn maxmin() {
        fn rec(a: &[i64], i: usize, grp: &mut Vec<i64>, best: &mut i64) {
            if i == a.len() {
                *best = (*best).max(*grp.iter().min().unwrap());
                return;
            }
            for g in 0..grp.len() {
                grp[g] += a[i];
                rec(a, i + 1, grp, best);
                grp[g] -= a[i];
            }
        }
        for _ in 0..500 {
            let n = rng(8) as usize;
            let k = 1 + rng(4) as usize;
            let a: Vec<i64> = (0..n).map(|_| rng(20) as i64).collect();
            let mut want = 0;
            if n >= k {
                rec(&a, 0, &mut vec![0; k], &mut want);
            }
            assert_eq!(maxmin_partition(k, &a), want, "{} {:?}", k, a);
        }
    }
}
