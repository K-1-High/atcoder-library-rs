//! 移植元: https://maspypy.github.io/library/string/lyndon.hpp
//!         https://maspypy.github.io/library/string/minimum_cyclic_shift.hpp
//!         https://maspypy.github.io/library/string/find_runs.hpp
//!         https://maspypy.github.io/library/string/edit_distance.hpp
//!         https://maspypy.github.io/library/string/longest_common_subsequence.hpp
//!         https://maspypy.github.io/library/string/longest_common_substring.hpp
//!         https://maspypy.github.io/library/string/is_subsequence.hpp
//!         https://maspypy.github.io/library/string/is_substring.hpp
//!         https://maspypy.github.io/library/string/count_subsequence.hpp
//!         https://maspypy.github.io/library/string/periods.hpp
//!         https://maspypy.github.io/library/string/wildcard_pattern_matching.hpp

use super::suffix_array::SuffixArray;
use crate::poly::ntt::middle_product;
use crate::random::rng;
use rustc_hash::{FxHashMap, FxHashSet};
use std::ops::{Add, Sub};

// region: ZArray
/// z[i] = s と s[i..] の最長共通接頭辞の長さ(z[0] = |s|)。
pub(crate) fn z_array<T: PartialEq>(s: &[T]) -> Vec<usize> {
    let n = s.len();
    let mut z = vec![0; n];
    if n == 0 {
        return z;
    }
    z[0] = n;
    let (mut l, mut r) = (0, 0);
    for i in 1..n {
        let mut k = if i < r { z[i - l].min(r - i) } else { 0 };
        while i + k < n && s[k] == s[i + k] {
            k += 1;
        }
        z[i] = k;
        if i + k > r {
            (l, r) = (i, i + k);
        }
    }
    z
}
// endregion

// region: Lyndon
/// 文字を1つずつ足しながら Lyndon 分解(辞書順で広義単調減少な Lyndon 語への分解)を保つ。
#[derive(Clone)]
pub struct IncrementalLyndonFactorization<T> {
    pub s: Vec<T>,
    i: usize,
    j: usize,
    k: usize,
    /// minimum_suffix_len[n] = 長さ n の接頭辞の、辞書順最小の接尾辞の長さ(= Lyndon 分解の最後の語の長さ)。
    pub minimum_suffix_len: Vec<usize>,
}

impl<T: Ord + Copy> Default for IncrementalLyndonFactorization<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord + Copy> IncrementalLyndonFactorization<T> {
    pub fn new() -> Self {
        Self {
            s: Vec::new(),
            i: 0,
            j: 0,
            k: 0,
            minimum_suffix_len: vec![0],
        }
    }

    /// 文字 c を足し、今の列の最小接尾辞の長さを返す。
    pub fn add(&mut self, c: T) -> usize {
        self.s.push(c);
        let (s, n) = (&self.s, self.s.len());
        let (mut i, mut j, mut k) = (self.i, self.j, self.k);
        // s[j..i) は、長さ i - k の Lyndon 語の繰り返し(と、その接頭辞)
        while i < n {
            if k == i {
                i += 1;
            } else if s[k] == s[i] {
                k += 1;
                i += 1;
            } else if s[k] < s[i] {
                k = j;
                i += 1;
            } else {
                j += (i - j) / (i - k) * (i - k);
                i = j;
                k = j;
            }
        }
        (self.i, self.j, self.k) = (i, j, k);
        let v = if (i - j) % (i - k) == 0 {
            i - k
        } else {
            self.minimum_suffix_len[k]
        };
        self.minimum_suffix_len.push(v);
        v
    }

    /// 今の列の Lyndon 分解の区切り位置(0 と |s| を含む)。
    pub fn factorize(&self) -> Vec<usize> {
        let mut i = self.s.len();
        let mut res = Vec::new();
        while i > 0 {
            res.push(i);
            i -= self.minimum_suffix_len[i];
        }
        res.push(0);
        res.reverse();
        res
    }
}
// endregion

// region: MinimumCyclicShift
/// 巡回シフトのうち辞書順最小になるものの開始位置。
pub fn minimum_cyclic_shift<T: Ord>(s: &[T]) -> usize {
    let n = s.len();
    let at = |i: usize| &s[if i < n { i } else { i - n }];
    let (mut i, mut ans) = (0, 0);
    while i < n {
        ans = i;
        let (mut j, mut k) = (i + 1, i);
        while j < i + n && at(k) <= at(j) {
            if at(k) < at(j) {
                k = i;
            } else {
                k += 1;
            }
            j += 1;
        }
        while i <= k {
            i += j - k;
        }
    }
    ans
}
// endregion

// region: FindRuns requires=ZArray
/// 連(run)の一覧 (周期 p, l, r)。s[l..r) は最小周期 p を持ち r - l >= 2p で、左右どちらにも伸ばせない。
/// 個数は n 未満、Σ (r - l) / p は $O(n)$。
pub fn find_runs<T: PartialEq + Clone>(s: &[T]) -> Vec<(usize, usize, usize)> {
    // 左半分 left の末尾と右半分 right の先頭をまたぐ周期 p の区間。(p, 左へ伸びる長さ, 右へ伸びる長さ)
    fn solve_sub<T: PartialEq + Clone>(left: &[T], right: &[T]) -> Vec<(usize, usize, usize)> {
        let (n, m) = (left.len(), right.len());
        let rev: Vec<T> = left.iter().rev().cloned().collect();
        let t = [right, left, right].concat();
        let (zs, zt) = (z_array(&rev), z_array(&t));
        let mut res = Vec::new();
        for p in 1..=n {
            let a = if p == n { p } else { (zs[p] + p).min(n) };
            let b = zt[n + m - p].min(m);
            if a + b >= 2 * p {
                res.push((p, a, b));
            }
        }
        res
    }
    let n = s.len();
    let mut by_p: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n + 1];
    let mut st = vec![(0, n)];
    while let Some((l, r)) = st.pop() {
        if r - l <= 1 {
            continue;
        }
        let m = (l + r) / 2;
        st.push((l, m));
        st.push((m, r));
        for (p, a, b) in solve_sub(&s[l..m], &s[m..r]) {
            by_p[p].push((m - a, m + b));
        }
        let rl: Vec<T> = s[l..m].iter().rev().cloned().collect();
        let rr: Vec<T> = s[m..r].iter().rev().cloned().collect();
        for (p, a, b) in solve_sub(&rr, &rl) {
            by_p[p].push((m - b, m + a));
        }
    }
    let mut res = Vec::new();
    let mut done: FxHashSet<(usize, usize)> = FxHashSet::default();
    for (p, lr) in by_p.iter_mut().enumerate() {
        lr.sort_unstable_by_key(|&(l, r)| (l, std::cmp::Reverse(r)));
        let mut far = 0;
        for &(l, r) in lr.iter() {
            if r > far {
                far = r;
                // 同じ区間が周期の倍数でも出るので、小さい周期のものだけ残す
                if done.insert((l, r)) {
                    res.push((p, l, r));
                }
            }
        }
    }
    res
}
// endregion

// region: EditDistance
/// 編集距離(1文字の挿入・削除・置換の最小回数)。$O(NM)$。
pub fn edit_distance<T: PartialEq>(s: &[T], t: &[T]) -> usize {
    let (n, m) = (s.len(), t.len());
    let mut dp: Vec<usize> = (0..=m).collect();
    for i in 0..n {
        let mut newdp = vec![0; m + 1];
        newdp[0] = i + 1;
        for j in 0..m {
            newdp[j + 1] = (dp[j + 1] + 1).min(newdp[j] + 1).min(dp[j] + (s[i] != t[j]) as usize);
        }
        dp = newdp;
    }
    dp[m]
}
// endregion

// region: Lcs
/// 最長共通部分列の長さ。$O(NM)$、メモリ $O(M)$。
pub fn longest_common_subsequence<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let n = b.len();
    let mut dp = vec![0usize; n + 1];
    for x in a {
        for i in (0..n).rev() {
            if *x == b[i] {
                dp[i + 1] = dp[i + 1].max(dp[i] + 1);
            }
        }
        for i in 0..n {
            dp[i + 1] = dp[i + 1].max(dp[i]);
        }
    }
    dp[n]
}

/// 最長共通部分列を1つ、使う位置の組 (i, j)(a[i] = b[j])の列で返す。$O(NM)$。
pub fn restore_longest_common_subsequence<T: PartialEq>(a: &[T], b: &[T]) -> Vec<(usize, usize)> {
    let (n, m) = (a.len(), b.len());
    let w = m + 1;
    let mut dp = vec![0u32; (n + 1) * w];
    for i in 0..n {
        let (prev, cur) = dp[i * w..].split_at_mut(w);
        cur[..w].copy_from_slice(prev);
        for j in 0..m {
            cur[j + 1] = cur[j + 1].max(cur[j]);
            if a[i] == b[j] {
                cur[j + 1] = cur[j + 1].max(prev[j] + 1);
            }
        }
    }
    let mut res = Vec::new();
    let (mut i, mut j) = (n, m);
    while dp[i * w + j] > 0 {
        if dp[i * w + j] == dp[(i - 1) * w + j] {
            i -= 1;
        } else if dp[i * w + j] == dp[i * w + j - 1] {
            j -= 1;
        } else {
            i -= 1;
            j -= 1;
            res.push((i, j));
        }
    }
    res.reverse();
    res
}
// endregion

// region: LongestCommonSubstring requires=SuffixArray
/// 最長共通部分文字列(連続)。(a, b, c, d) で s[a..b) = t[c..d)。なければ (0, 0, 0, 0)。
pub fn longest_common_substring<T: Ord + Copy>(s: &[T], t: &[T]) -> (usize, usize, usize, usize) {
    // s と t の間に、どちらにも現れない値をはさんでつなぐ
    let mut st: Vec<Option<T>> = s.iter().map(|&c| Some(c)).collect();
    st.push(None);
    st.extend(t.iter().map(|&c| Some(c)));
    let x = SuffixArray::new(&st);
    let mut res = (0, 0, 0, 0);
    let mut best = 0;
    for i in 0..st.len() - 1 {
        let (i1, i2) = (x.sa[i].min(x.sa[i + 1]), x.sa[i].max(x.sa[i + 1]));
        if i1 < s.len() && s.len() < i2 && x.lcp[i] > best {
            best = x.lcp[i];
            let (a, b) = (i1, i2 - s.len() - 1);
            res = (a, a + best, b, b + best);
        }
    }
    res
}
// endregion

// region: IsSubsequence requires=ZArray
/// s が t の部分列(連続でなくてよい)か。
pub fn is_subsequence<T: PartialEq>(s: &[T], t: &[T]) -> bool {
    let mut it = t.iter();
    s.iter().all(|c| it.any(|d| d == c))
}

/// s が t の連続部分列か。Z algorithm で線形時間。
pub fn is_substring<T: PartialEq + Clone>(s: &[T], t: &[T]) -> bool {
    let n = s.len();
    if n == 0 {
        return true;
    }
    let z = z_array(&[s, t].concat());
    z[n..].iter().any(|&v| v >= n)
}
// endregion

// region: Periods requires=ZArray
/// s の周期(s[i] = s[i + p] がすべての i で成り立つ p)を昇順に。|s| 自身も含む。
/// `is_divisor = true` なら |s| の約数だけ。
pub fn periods<T: PartialEq>(s: &[T], is_divisor: bool) -> Vec<usize> {
    let n = s.len();
    let z = z_array(s);
    (1..=n)
        .filter(|&p| (!is_divisor || n % p == 0) && (p == n || z[p] == n - p))
        .collect()
}
// endregion

// region: CountSubsequence
/// 相異なる部分列(空を含む)の個数。`one` は 1。mod を取る型で使う。
/// https://noshi91.hatenablog.com/entry/2023/02/26/135340
pub fn count_subsequence<C, T>(s: &[C], one: T) -> T
where
    C: Copy + Eq + std::hash::Hash,
    T: Copy + Add<Output = T> + Sub<Output = T>,
{
    let mut dp: FxHashMap<C, T> = FxHashMap::default();
    let mut sm = one;
    for &x in s {
        // 末尾に x を付けて増えるのは、前回 x を付けたとき以降に増えたぶんだけ
        match dp.insert(x, sm) {
            None => sm = sm + sm,
            Some(d) => sm = sm + sm - d,
        }
    }
    sm
}
// endregion

// region: WildcardPatternMatching requires=Ntt,Rng
/// s の各位置 i について、t が s[i..i + |t|) に一致するか。'?' はどの文字にも合う(s, t のどちらにあってもよい)。
/// 文字ごとの値に乱数を足し、Σ s t (s - t)^2 = 0 かを mod 998244353 で見る(偽陽性の確率は低い)。
pub fn wildcard_pattern_matching<T: Copy + Into<u64>>(s: &[T], t: &[T]) -> Vec<bool> {
    type Mint = ac_library::ModInt998244353;
    assert!(s.len() >= t.len());
    let shift = rng(998244353);
    let val = |c: T| {
        let c = c.into();
        if c == '?' as u64 {
            Mint::new(0)
        } else {
            Mint::new(c + 1 + shift)
        }
    };
    let f1: Vec<Mint> = s.iter().map(|&c| val(c)).collect();
    let g1: Vec<Mint> = t.iter().map(|&c| val(c)).collect();
    let f2: Vec<Mint> = f1.iter().map(|&x| x * x).collect();
    let f3: Vec<Mint> = f1.iter().zip(&f2).map(|(&x, &y)| x * y).collect();
    let g2: Vec<Mint> = g1.iter().map(|&x| x * x).collect();
    let g3: Vec<Mint> = g1.iter().zip(&g2).map(|(&x, &y)| x * y).collect();
    let a = middle_product(&f1, &g3);
    let b = middle_product(&f2, &g2);
    let c = middle_product(&f3, &g1);
    (0..a.len())
        .map(|i| a[i] - b[i] - b[i] + c[i] == Mint::new(0))
        .collect()
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    fn random(n: usize, sigma: u64) -> Vec<u8> {
        (0..n).map(|_| b'a' + rng(sigma) as u8).collect()
    }

    #[test]
    fn lyndon_and_shift() {
        for _ in 0..3000 {
            let n = 1 + rng(14) as usize;
            let s = random(n, 1 + rng(3));
            let mut lf = IncrementalLyndonFactorization::new();
            for (i, &c) in s.iter().enumerate() {
                let len = lf.add(c);
                // 最小の接尾辞
                let best = (0..=i).min_by_key(|&j| &s[j..=i]).unwrap();
                assert_eq!(len, i + 1 - best);
            }
            let cut = lf.factorize();
            assert_eq!((cut[0], *cut.last().unwrap()), (0, n));
            let words: Vec<&[u8]> = cut.windows(2).map(|w| &s[w[0]..w[1]]).collect();
            assert!(words.windows(2).all(|w| w[0] >= w[1]));
            for w in &words {
                assert!((1..w.len()).all(|k| *w < &w[k..]));
            }
            let rot = |i: usize| [&s[i..], &s[..i]].concat();
            let i = minimum_cyclic_shift(&s);
            assert_eq!(rot(i), (0..n).map(rot).min().unwrap());
        }
        assert_eq!(minimum_cyclic_shift::<u8>(&[]), 0);
    }

    #[test]
    fn runs() {
        for _ in 0..3000 {
            let n = rng(30) as usize;
            let s = random(n, 1 + rng(3));
            let mut want = Vec::new();
            let mut seen = FxHashSet::default();
            for p in 1..=n {
                let mut l = 0;
                while l + p < n {
                    if s[l] != s[l + p] {
                        l += 1;
                        continue;
                    }
                    let mut r = l;
                    while r + p < n && s[r] == s[r + p] {
                        r += 1;
                    }
                    // [l, r + p) が周期 p の極大区間
                    if r + p - l >= 2 * p && seen.insert((l, r + p)) {
                        want.push((p, l, r + p));
                    }
                    l = r + 1;
                }
            }
            let mut got = find_runs(&s);
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want, "{:?}", String::from_utf8(s).unwrap());
        }
    }

    #[test]
    fn dp_naive() {
        for _ in 0..2000 {
            let (s, t) = (random(rng(9) as usize, 3), random(rng(9) as usize, 3));
            let (n, m) = (s.len(), t.len());
            let mut ed = vec![vec![0; m + 1]; n + 1];
            let mut lcs = vec![vec![0; m + 1]; n + 1];
            for i in 0..=n {
                for j in 0..=m {
                    ed[i][j] = if i == 0 || j == 0 {
                        i + j
                    } else {
                        (ed[i - 1][j] + 1)
                            .min(ed[i][j - 1] + 1)
                            .min(ed[i - 1][j - 1] + (s[i - 1] != t[j - 1]) as usize)
                    };
                    if i > 0 && j > 0 {
                        lcs[i][j] = lcs[i - 1][j]
                            .max(lcs[i][j - 1])
                            .max(lcs[i - 1][j - 1] + (s[i - 1] == t[j - 1]) as usize);
                    }
                }
            }
            assert_eq!(edit_distance(&s, &t), ed[n][m]);
            assert_eq!(longest_common_subsequence(&s, &t), lcs[n][m]);
            let pairs = restore_longest_common_subsequence(&s, &t);
            assert_eq!(pairs.len(), lcs[n][m]);
            assert!(pairs.iter().all(|&(i, j)| s[i] == t[j]));
            assert!(pairs.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1));

            let (a, b, c, d) = longest_common_substring(&s, &t);
            assert_eq!(s[a..b], t[c..d]);
            let best = (0..n)
                .flat_map(|i| (0..m).map(move |j| (i, j)))
                .map(|(i, j)| {
                    (0..)
                        .take_while(|&k| i + k < n && j + k < m && s[i + k] == t[j + k])
                        .count()
                })
                .max()
                .unwrap_or(0);
            assert_eq!(b - a, best);

            let subseq = (0..1u32 << m).any(|mask| {
                (0..m)
                    .filter(|&j| mask & (1 << j) != 0)
                    .map(|j| t[j])
                    .eq(s.iter().copied())
            });
            assert_eq!(is_subsequence(&s, &t), subseq);
            assert_eq!(is_substring(&s, &t), n == 0 || t.windows(n).any(|w| w == &s[..]));
            let mut all = FxHashSet::default();
            for mask in 0..1u32 << n {
                all.insert(
                    (0..n)
                        .filter(|&j| mask & (1 << j) != 0)
                        .map(|j| s[j])
                        .collect::<Vec<u8>>(),
                );
            }
            assert_eq!(count_subsequence(&s, 1i64), all.len() as i64);
            for div in [false, true] {
                let want: Vec<usize> = (1..=n)
                    .filter(|&p| (!div || n % p == 0) && (0..n - p).all(|i| s[i] == s[i + p]))
                    .collect();
                assert_eq!(periods(&s, div), want);
            }
        }
    }

    #[test]
    fn wildcard() {
        for _ in 0..500 {
            let m = rng(8) as usize;
            let n = m + rng(100) as usize;
            let make = |len: usize| -> Vec<u8> {
                (0..len)
                    .map(|_| if rng(4) == 0 { b'?' } else { b'a' + rng(2) as u8 })
                    .collect()
            };
            let (s, t) = (make(n), make(m));
            let want: Vec<bool> = (0..=n - m)
                .map(|i| (0..m).all(|j| s[i + j] == b'?' || t[j] == b'?' || s[i + j] == t[j]))
                .collect();
            assert_eq!(wildcard_pattern_matching(&s, &t), want);
        }
    }
}
