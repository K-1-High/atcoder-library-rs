//! 移植元: https://maspypy.github.io/library/string/kmp.hpp ほか
//! (manacher, run_length)

// region: Kmp
/// `res[n]` = s[0..n) の、自分自身ではない最長の border(接頭辞かつ接尾辞)の長さ。長さ n + 1。
/// パターン検索は `find_all` を使う。
pub fn kmp<T: PartialEq>(s: &[T]) -> Vec<usize> {
    let n = s.len();
    let mut res = vec![0; n + 1];
    for i in 2..=n {
        let mut k = res[i - 1];
        while k > 0 && s[k] != s[i - 1] {
            k = res[k];
        }
        res[i] = k + (s[k] == s[i - 1]) as usize;
    }
    res
}

/// text の中で pattern が現れる開始位置を昇順にすべて返す(重なりも数える)。O(|text| + |pattern|)。
/// 区切り文字を挟んだ連結列を作らずに済み、添字を引き直す必要もない。
pub fn find_all<T: PartialEq>(text: &[T], pattern: &[T]) -> Vec<usize> {
    let m = pattern.len();
    if m == 0 {
        return (0..=text.len()).collect();
    }
    let fail = kmp(pattern);
    let (mut res, mut k) = (vec![], 0);
    for (i, c) in text.iter().enumerate() {
        // 全部一致した直後は border へ縮めてから続ける
        while k > 0 && (k == m || pattern[k] != *c) {
            k = fail[k];
        }
        if pattern[k] == *c {
            k += 1;
        }
        if k == m {
            res.push(i + 1 - m);
        }
    }
    res
}
// endregion

// region: Manacher
/// 空でない極大な回文 [l, r) をすべて列挙する(奇数長・偶数長の両方)。O(n)。
/// 空になる中心は返さないので、戻り値の添字は中心の番号ではない。[l, r) の中心の番号は l + r - 1(0 以上 2n - 2 以下)。
pub fn manacher<T: PartialEq>(s: &[T]) -> Vec<(usize, usize)> {
    manacher_by(s.len(), |i, j| s[i] == s[j])
}

/// `manacher` の、文字の比較を関数で渡す版。`matches(i, j)`(i <= j)が「位置 i と j を対にしてよいか」。
/// 文字の一致以外の対応(括弧の対、補塩基など)で回文を考えるときに使う。
/// https://atcoder.jp/contests/xmascontest2015noon/tasks/xmascontest2015_c
pub fn manacher_by(n: usize, matches: impl Fn(usize, usize) -> bool) -> Vec<(usize, usize)> {
    if n == 0 {
        return vec![];
    }
    // 文字の間に仮の文字を入れた長さ 2n - 1 の列で考える(位置 i の奇数は「間」)
    let m = 2 * n - 1;
    let f = |i: usize, j: usize| i % 2 == 1 || matches(i / 2, j / 2);
    let mut dp = vec![0usize; m];
    let (mut i, mut j) = (0, 0);
    while i < m {
        while i >= j && i + j < m && f(i - j, i + j) {
            j += 1;
        }
        dp[i] = j;
        let mut k = 1;
        while i >= k && i + k < m && k < j && dp[i - k] != j - k {
            dp[i + k] = (j - k).min(dp[i - k]);
            k += 1;
        }
        i += k;
        j = j.saturating_sub(k);
    }
    let mut res = vec![];
    for (i, &d) in dp.iter().enumerate() {
        // 仮の列の [i - d + 1, i + d - 1] のうち、本物の文字の範囲
        let (i, d) = (i as i64, d as i64);
        let (lo, hi) = (i + 1 - d, i + d - 1);
        let (l, r) = ((lo + 1).div_euclid(2), hi.div_euclid(2));
        if l <= r {
            res.push((l as usize, r as usize + 1));
        }
    }
    res
}
// endregion

// region: RunLength
/// 連続する同じ値をまとめる: [(値, 個数)]。
pub fn run_length<T: PartialEq + Clone>(s: &[T]) -> Vec<(T, usize)> {
    let mut res: Vec<(T, usize)> = vec![];
    for x in s {
        match res.last_mut() {
            Some((y, c)) if y == x => *c += 1,
            _ => res.push((x.clone(), 1)),
        }
    }
    res
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        for _ in 0..500 {
            let n = rng(15) as usize;
            let s: Vec<u8> = (0..n).map(|_| b'a' + rng(3) as u8).collect();
            let t: Vec<u8> = (0..rng(20) as usize).map(|_| b'a' + rng(2) as u8).collect();
            let p = &s[..rng(4).min(n as u64) as usize];
            let want: Vec<usize> = (0..=t.len()).filter(|&i| t[i..].starts_with(p)).collect();
            assert_eq!(find_all(&t, p), want);
            let k = kmp(&s);
            for i in 0..=n {
                let best = (0..i).rev().find(|&b| s[..b] == s[i - b..i]).unwrap_or(0);
                assert_eq!(k[i], best);
            }
            let pal = |l: usize, r: usize| (l..r).all(|i| s[i] == s[l + r - 1 - i]);
            let mut want = vec![];
            for l in 0..n {
                for r in l + 1..=n {
                    if pal(l, r) && (l == 0 || r == n || s[l - 1] != s[r]) {
                        want.push((l, r));
                    }
                }
            }
            let mut got = manacher(&s);
            got.sort();
            want.sort();
            assert_eq!(got, want);
            let rl = run_length(&s);
            assert_eq!(rl.iter().map(|x| x.1).sum::<usize>(), n);
            let back: Vec<u8> = rl.iter().flat_map(|&(c, k)| std::iter::repeat_n(c, k)).collect();
            assert_eq!(back, s);
        }
    }

    #[test]
    fn manacher_with_matcher() {
        use crate::random::rng;
        for _ in 0..500 {
            let n = rng(14) as usize;
            // 0 と 1、2 と 3 が対になる(同じ文字どうしは対にならない)
            let s: Vec<u8> = (0..n).map(|_| rng(4) as u8).collect();
            let ok = |i: usize, j: usize| s[i] ^ s[j] == 1;
            let got = manacher_by(n, ok);
            // 中心ごとに、対になっていられる極大な区間を素朴に
            let mut want = Vec::new();
            for c in 0..2 * n.max(1) - 1 {
                if n == 0 {
                    break;
                }
                // 中心 c/2(偶数なら文字、奇数なら文字の間)
                let (mut l, mut r) = if c % 2 == 0 { (c / 2, c / 2) } else { (c / 2 + 1, c / 2) };
                if c % 2 == 0 && !ok(l, r) {
                    continue;
                }
                while l > 0 && r + 1 < n && ok(l - 1, r + 1) {
                    l -= 1;
                    r += 1;
                }
                if l <= r {
                    want.push((l, r + 1));
                }
            }
            assert_eq!(got, want);
        }
    }
}
