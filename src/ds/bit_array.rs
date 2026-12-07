//! 移植元: https://maspypy.github.io/library/ds/bit_array.hpp

// region: BitArray
/// 長さを後から変えられるビット列。64 bit ごとにまとめて持つ。
/// 範囲への or / xor / and / 代入(ずらして重ねる)と切り出しができるので、bitset DP に使う。
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct BitArray {
    n: usize,
    pub dat: Vec<u64>,
}

impl BitArray {
    /// 長さ n、全部 x。
    pub fn new(n: usize, x: bool) -> Self {
        let mut res = Self {
            n,
            dat: vec![if x { !0 } else { 0 }; (n + 63) >> 6],
        };
        res.resize(n);
        res
    }

    /// '0' と '1' の文字列から作る。
    pub fn from_str(s: &str) -> Self {
        let mut res = Self::new(s.len(), false);
        for (i, c) in s.bytes().enumerate() {
            res.set(i, c == b'1');
        }
        res
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// 長さを n にする。伸ばしたぶんは 0。
    pub fn resize(&mut self, n: usize) {
        self.dat.resize((n + 63) >> 6, 0);
        let r = n & 63;
        if r != 0 {
            *self.dat.last_mut().unwrap() &= (1u64 << r) - 1;
        }
        self.n = n;
    }

    pub fn fill0(&mut self) {
        self.dat.fill(0);
    }

    pub fn fill1(&mut self) {
        self.dat.fill(!0);
        self.resize(self.n);
    }

    pub fn push(&mut self, b: bool) {
        self.resize(self.n + 1);
        self.set(self.n - 1, b);
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        assert!(i < self.n);
        self.dat[i >> 6] & (1 << (i & 63)) != 0
    }

    #[inline]
    pub fn set(&mut self, i: usize, b: bool) {
        assert!(i < self.n);
        let mask = 1u64 << (i & 63);
        if b {
            self.dat[i >> 6] |= mask;
        } else {
            self.dat[i >> 6] &= !mask;
        }
    }

    #[inline]
    pub fn flip(&mut self, i: usize) {
        assert!(i < self.n);
        self.dat[i >> 6] ^= 1u64 << (i & 63);
    }

    pub fn and_with(&mut self, p: &Self) {
        assert_eq!(self.n, p.n);
        self.dat.iter_mut().zip(&p.dat).for_each(|(a, b)| *a &= b);
    }

    pub fn or_with(&mut self, p: &Self) {
        assert_eq!(self.n, p.n);
        self.dat.iter_mut().zip(&p.dat).for_each(|(a, b)| *a |= b);
    }

    pub fn xor_with(&mut self, p: &Self) {
        assert_eq!(self.n, p.n);
        self.dat.iter_mut().zip(&p.dat).for_each(|(a, b)| *a ^= b);
    }

    /// self から other の要素を取り除く(self & !other)。
    pub fn set_minus_with(&mut self, other: &Self) {
        assert_eq!(self.n, other.n);
        self.dat.iter_mut().zip(&other.dat).for_each(|(a, b)| *a &= !b);
    }

    /// 1 の個数。
    pub fn count(&self) -> usize {
        self.dat.iter().map(|v| v.count_ones() as usize).sum()
    }

    /// 共通部分の大きさ(mod 2 ではない)。
    pub fn dot(&self, p: &Self) -> usize {
        assert_eq!(self.n, p.n);
        self.dat
            .iter()
            .zip(&p.dat)
            .map(|(a, b)| (a & b).count_ones() as usize)
            .sum()
    }

    /// i 以上で最小の 1 の位置。
    pub fn next(&self, i: usize) -> Option<usize> {
        if i >= self.n {
            return None;
        }
        let k = i >> 6;
        // 右シフトして左シフトで戻し、i より下のビットだけを落とす
        let x = self.dat[k] >> (i & 63) << (i & 63);
        if x != 0 {
            return Some(k << 6 | x.trailing_zeros() as usize);
        }
        (k + 1..self.dat.len())
            .find(|&j| self.dat[j] != 0)
            .map(|j| j << 6 | self.dat[j].trailing_zeros() as usize)
    }

    /// i 以下で最大の 1 の位置。
    pub fn prev(&self, i: usize) -> Option<usize> {
        if self.n == 0 {
            return None;
        }
        let i = i.min(self.n - 1);
        let k = i >> 6;
        let x = self.dat[k] & (!0u64 >> (63 - (i & 63)));
        if x != 0 {
            return Some(k << 6 | (x.ilog2() as usize));
        }
        (0..k)
            .rev()
            .find(|&j| self.dat[j] != 0)
            .map(|j| j << 6 | (self.dat[j].ilog2() as usize))
    }

    /// [l, r) を切り出した新しい列。
    pub fn slice(&self, l: usize, mut r: usize) -> Self {
        assert!(l <= r && r <= self.n);
        let mut p = Self::new(r - l, false);
        for _ in 0..(r - l) & 63 {
            p.set(r - l - 1, self.get(r - 1));
            r -= 1;
        }
        let n = (r - l) >> 6;
        let (hi, s) = (l & 63, l >> 6);
        if hi == 0 {
            p.dat[..n].copy_from_slice(&self.dat[s..s + n]);
        } else {
            for i in 0..n {
                p.dat[i] = self.dat[s + i] >> hi | self.dat[s + i + 1] << (64 - hi);
            }
        }
        p
    }

    /// [l, r) の 1 の個数。
    pub fn count_range(&self, mut l: usize, mut r: usize) -> usize {
        assert!(l <= r && r <= self.n);
        let mut cnt = 0;
        while l < r && l & 63 != 0 {
            cnt += self.get(l) as usize;
            l += 1;
        }
        while l < r && r & 63 != 0 {
            r -= 1;
            cnt += self.get(r) as usize;
        }
        cnt + self.dat[l >> 6..r >> 6]
            .iter()
            .map(|v| v.count_ones() as usize)
            .sum::<usize>()
    }

    /// [l, r) の各ビットを op(今の値, p の値) にする。p の長さは r - l。
    #[inline]
    fn range_op(&mut self, mut l: usize, mut r: usize, p: &Self, op: impl Fn(u64, u64) -> u64) {
        assert!(l <= r && r <= self.n);
        assert_eq!(p.n, r - l);
        let (mut a, mut b) = (0, p.n);
        let bit = |this: &mut Self, i: usize, j: usize| {
            let v = op(this.get(i) as u64, p.get(j) as u64) & 1;
            this.set(i, v == 1);
        };
        while l < r && l & 63 != 0 {
            bit(self, l, a);
            l += 1;
            a += 1;
        }
        while l < r && r & 63 != 0 {
            r -= 1;
            b -= 1;
            bit(self, r, b);
        }
        // p[a..b] を、語の境界に揃った [l, r) へ
        let (wl, n, s, hi) = (l >> 6, (r - l) >> 6, a >> 6, a & 63);
        if hi == 0 {
            for i in 0..n {
                self.dat[wl + i] = op(self.dat[wl + i], p.dat[s + i]);
            }
        } else {
            for i in 0..n {
                self.dat[wl + i] = op(self.dat[wl + i], p.dat[s + i] >> hi | p.dat[s + i + 1] << (64 - hi));
            }
        }
    }

    /// [l, r) に p を代入する。
    pub fn assign_to_range(&mut self, l: usize, r: usize, p: &Self) {
        self.range_op(l, r, p, |_, y| y);
    }

    /// [l, r) に p を xor する。
    pub fn xor_to_range(&mut self, l: usize, r: usize, p: &Self) {
        self.range_op(l, r, p, |x, y| x ^ y);
    }

    /// [l, r) に p を and する。
    pub fn and_to_range(&mut self, l: usize, r: usize, p: &Self) {
        self.range_op(l, r, p, |x, y| x & y);
    }

    /// [l, r) に p を or する。
    pub fn or_to_range(&mut self, l: usize, r: usize, p: &Self) {
        self.range_op(l, r, p, |x, y| x | y);
    }

    /// p の 1 が位置 i 以降にしかないとして、p を xor する(掃き出し法で使う)。
    pub fn xor_suffix(&mut self, i: usize, p: &Self) {
        assert!(self.n == p.n && i < self.n);
        // 前提が崩れると、i より前のビットが黙って xor されず掃き出しの結果が狂う。O(n / 64) なので debug のみ
        debug_assert!(
            p.dat[..i / 64].iter().all(|&w| w == 0) && p.dat[i / 64] & ((1u64 << (i % 64)) - 1) == 0,
            "xor_suffix: p に位置 {i} より前の 1 がある"
        );
        for k in i / 64..self.dat.len() {
            self.dat[k] ^= p.dat[k];
        }
    }

    #[inline]
    fn range_fill(&mut self, mut l: usize, mut r: usize, bit: impl Fn(&mut Self, usize), word: impl Fn(&mut u64)) {
        assert!(l <= r && r <= self.n);
        while l < r && l & 63 != 0 {
            bit(self, l);
            l += 1;
        }
        while l < r && r & 63 != 0 {
            r -= 1;
            bit(self, r);
        }
        self.dat[l >> 6..r >> 6].iter_mut().for_each(word);
    }

    /// [l, r) を 1 にする。
    pub fn set_range(&mut self, l: usize, r: usize) {
        self.range_fill(l, r, |t, i| t.set(i, true), |w| *w = !0);
    }

    /// [l, r) を 0 にする。
    pub fn reset_range(&mut self, l: usize, r: usize) {
        self.range_fill(l, r, |t, i| t.set(i, false), |w| *w = 0);
    }

    /// [l, r) を反転する。
    pub fn flip_range(&mut self, l: usize, r: usize) {
        self.range_fill(l, r, |t, i| t.flip(i), |w| *w = !*w);
    }

    pub fn any(&self) -> bool {
        self.dat.iter().any(|&v| v != 0)
    }

    pub fn all(&self) -> bool {
        self.count() == self.n
    }

    pub fn has_intersection(&self, other: &Self) -> bool {
        assert_eq!(self.n, other.n);
        self.dat.iter().zip(&other.dat).any(|(a, b)| a & b != 0)
    }

    pub fn is_subset(&self, other: &Self) -> bool {
        assert_eq!(self.n, other.n);
        self.dat.iter().zip(&other.dat).all(|(a, b)| a & b == *a)
    }

    /// 並びを逆にした列。
    pub fn reversed(&self) -> Self {
        // 語の並びと語の中のビットを両方逆にすると全体が逆になる。端数は先頭側に余白として出るので slice で捨てる
        let m = self.dat.len() * 64;
        let mut a = self.clone();
        a.resize(m);
        a.dat.reverse();
        a.dat.iter_mut().for_each(|x| *x = x.reverse_bits());
        a.slice(m - self.n, m)
    }

    /// [l, r) にある 1 の位置を昇順に。
    pub fn ones(&self, l: usize, r: usize) -> impl Iterator<Item = usize> + '_ {
        assert!(l <= r && r <= self.n);
        let mut p = if l < r { self.next(l) } else { None };
        std::iter::from_fn(move || {
            let cur = p.filter(|&c| c < r)?;
            p = self.next(cur + 1);
            Some(cur)
        })
    }

    /// self と other の両方で 1 である位置を昇順に。
    pub fn intersection_ones<'a>(&'a self, other: &'a Self) -> impl Iterator<Item = usize> + 'a {
        assert_eq!(self.n, other.n);
        self.dat.iter().zip(&other.dat).enumerate().flat_map(|(i, (a, b))| {
            let mut x = a & b;
            std::iter::from_fn(move || {
                if x == 0 {
                    return None;
                }
                let k = x.trailing_zeros() as usize;
                x &= x - 1;
                Some(i << 6 | k)
            })
        })
    }

    /// 1 の位置の一覧。
    pub fn collect_idx(&self) -> Vec<usize> {
        self.ones(0, self.n).collect()
    }

    /// 長さを変えずに k ビット左(添字が大きい側)へずらす。はみ出したぶんは捨て、空いたところは 0。O(n / 64)。
    pub fn shl(&self, k: usize) -> Self {
        let mut res = self.clone();
        (0..self.dat.len()).for_each(|i| res.dat[i] = self.word_shl(i, k));
        res.resize(self.n);
        res
    }

    /// 長さを変えずに k ビット右(添字が小さい側)へずらす。はみ出したぶんは捨て、空いたところは 0。O(n / 64)。
    pub fn shr(&self, k: usize) -> Self {
        let mut res = self.clone();
        (0..self.dat.len()).for_each(|i| res.dat[i] = self.word_shr(i, k));
        res
    }

    /// self |= self << k(長さ不変)。bitset DP の `dp |= dp << w` を、コピーも slice も使わず 1 回で書く。O(n / 64)。
    pub fn or_shifted(&mut self, k: usize) {
        // 上の語から更新すれば、下の語はまだ元の値なので self 自身を読んでよい
        for i in (0..self.dat.len()).rev() {
            self.dat[i] |= self.word_shl(i, k);
        }
        self.resize(self.n);
    }

    /// self << k の第 i 語(長さの外へ出るぶんは resize で落とす前提)。
    fn word_shl(&self, i: usize, k: usize) -> u64 {
        let (w, b) = (k >> 6, k & 63);
        if i < w {
            return 0;
        }
        let lo = self.dat[i - w] << b;
        if b > 0 && i > w { lo | self.dat[i - w - 1] >> (64 - b) } else { lo }
    }

    /// self >> k の第 i 語。
    fn word_shr(&self, i: usize, k: usize) -> u64 {
        let (w, b) = (k >> 6, k & 63);
        if i + w >= self.dat.len() {
            return 0;
        }
        let hi = self.dat[i + w] >> b;
        if b > 0 && i + w + 1 < self.dat.len() { hi | self.dat[i + w + 1] << (64 - b) } else { hi }
    }

    /// a[i] <- a[0] ^ a[1] ^ ... ^ a[i]。
    /// 語の中は shift と xor を 1, 2, 4, ..., 32 と倍々にして 6 回で接頭辞 xor にし、語をまたぐ分は carry で渡す。
    pub fn prefix_xor_sum(&mut self) {
        let mut carry = 0;
        for a in self.dat.iter_mut() {
            *a ^= carry;
            carry = (a.count_ones() & 1) as u64;
            for k in 0..6 {
                *a ^= *a << (1 << k);
            }
        }
        self.resize(self.n);
    }
}

impl std::fmt::Display for BitArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s: String = (0..self.n).map(|i| if self.get(i) { '1' } else { '0' }).collect();
        f.write_str(&s)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn random(n: usize) -> (BitArray, Vec<bool>) {
        let v: Vec<bool> = (0..n).map(|_| rng(2) == 0).collect();
        let mut b = BitArray::new(n, false);
        for i in 0..n {
            b.set(i, v[i]);
        }
        (b, v)
    }

    fn check(b: &BitArray, v: &[bool]) {
        assert_eq!(b.len(), v.len());
        assert_eq!(
            b.to_string(),
            v.iter().map(|&x| if x { '1' } else { '0' }).collect::<String>()
        );
        // 長さより先のビットが残っていないこと
        assert_eq!(b.count(), v.iter().filter(|&&x| x).count());
    }

    fn range(n: usize) -> (usize, usize) {
        let (l, r) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
        (l.min(r), l.max(r))
    }

    #[test]
    fn naive() {
        for _ in 0..3000 {
            let n = rng(200) as usize;
            let (mut b, mut v) = random(n);
            check(&b, &v);
            let (l, r) = range(n);
            let (p, pv) = random(r - l);
            match rng(12) {
                0 => {
                    b.or_to_range(l, r, &p);
                    (l..r).for_each(|i| v[i] |= pv[i - l]);
                }
                1 => {
                    b.xor_to_range(l, r, &p);
                    (l..r).for_each(|i| v[i] ^= pv[i - l]);
                }
                2 => {
                    b.and_to_range(l, r, &p);
                    (l..r).for_each(|i| v[i] &= pv[i - l]);
                }
                3 => {
                    b.assign_to_range(l, r, &p);
                    (l..r).for_each(|i| v[i] = pv[i - l]);
                }
                4 => {
                    b.set_range(l, r);
                    v[l..r].fill(true);
                }
                5 => {
                    b.reset_range(l, r);
                    v[l..r].fill(false);
                }
                6 => {
                    b.flip_range(l, r);
                    (l..r).for_each(|i| v[i] = !v[i]);
                }
                7 => {
                    b = b.slice(l, r);
                    v = v[l..r].to_vec();
                }
                8 => {
                    b = b.reversed();
                    v.reverse();
                }
                9 => {
                    b.prefix_xor_sum();
                    for i in 1..n {
                        v[i] ^= v[i - 1];
                    }
                }
                10 => {
                    let m = rng(200) as usize;
                    b.resize(m);
                    v.resize(m, false);
                    b.push(true);
                    v.push(true);
                }
                _ => {
                    let (q, qv) = random(n);
                    assert_eq!(b.dot(&q), (0..n).filter(|&i| v[i] && qv[i]).count());
                    assert_eq!(
                        b.intersection_ones(&q).collect::<Vec<_>>(),
                        (0..n).filter(|&i| v[i] && qv[i]).collect::<Vec<_>>()
                    );
                    assert_eq!(b.has_intersection(&q), (0..n).any(|i| v[i] && qv[i]));
                    assert_eq!(b.is_subset(&q), (0..n).all(|i| !v[i] || qv[i]));
                    match rng(4) {
                        0 => {
                            b.and_with(&q);
                            (0..n).for_each(|i| v[i] &= qv[i]);
                        }
                        1 => {
                            b.or_with(&q);
                            (0..n).for_each(|i| v[i] |= qv[i]);
                        }
                        2 => {
                            b.xor_with(&q);
                            (0..n).for_each(|i| v[i] ^= qv[i]);
                        }
                        _ => {
                            b.set_minus_with(&q);
                            (0..n).for_each(|i| v[i] &= !qv[i]);
                        }
                    }
                }
            }
            check(&b, &v);
            let n = v.len();
            let (l, r) = range(n);
            assert_eq!(b.count_range(l, r), v[l..r].iter().filter(|&&x| x).count());
            assert_eq!(
                b.ones(l, r).collect::<Vec<_>>(),
                (l..r).filter(|&i| v[i]).collect::<Vec<_>>()
            );
            assert_eq!(b.any(), v.contains(&true));
            assert_eq!(b.all(), !v.contains(&false));
            for i in 0..n + 2 {
                assert_eq!(b.next(i), (i..n).find(|&j| v[j]));
                assert_eq!(b.prev(i), (0..n.min(i + 1)).rev().find(|&j| v[j]));
            }
        }
        let mut b = BitArray::new(70, true);
        assert_eq!(b.count(), 70);
        b.fill0();
        assert!(!b.any());
        b.fill1();
        assert!(b.all());
        assert_eq!(BitArray::from_str("0110").collect_idx(), vec![1, 2]);
    }

    #[test]
    fn shift() {
        for _ in 0..3000 {
            let n = rng(300) as usize;
            let (b, v) = random(n);
            let k = rng(n as u64 + 70) as usize;
            let shl: Vec<bool> = (0..n).map(|i| i >= k && v[i - k]).collect();
            let shr: Vec<bool> = (0..n).map(|i| i + k < n && v[i + k]).collect();
            check(&b.shl(k), &shl);
            check(&b.shr(k), &shr);
            let mut c = b.clone();
            c.or_shifted(k);
            let want: Vec<bool> = (0..n).map(|i| v[i] || shl[i]).collect();
            check(&c, &want);
        }
    }

    #[test]
    fn xor_suffix() {
        let (mut a, av) = random(150);
        let mut p = BitArray::new(150, false);
        p.set_range(70, 150);
        a.xor_suffix(70, &p);
        for i in 0..150 {
            assert_eq!(a.get(i), av[i] ^ (i >= 70));
        }
    }

    #[test]
    #[should_panic(expected = "xor_suffix")]
    fn xor_suffix_rejects_bits_before_i() {
        let mut a = BitArray::new(150, false);
        let mut p = BitArray::new(150, false);
        p.set(69, true);
        a.xor_suffix(70, &p);
    }
}
