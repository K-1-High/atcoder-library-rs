//! 移植元: https://maspypy.github.io/library/ds/intervals.hpp

use crate::ds::fastset::FastSet;
use std::collections::BTreeMap;

// region: Intervals
/// 数直線を「同じ値が続く区間」の集まりとして持つ(区間代入を繰り返したあとの状態)。
/// 値の無い区間は `None`(C++ の `none_val` の代わり)。隣り合う同じ値の区間は自動で1つにまとめる。
/// 座標は [`Intervals::LLIM`, `Intervals::RLIM`) の i64。先に座標が分かるなら `IntervalsFast` の方が速い。
pub struct Intervals<T> {
    dat: BTreeMap<i64, Option<T>>,
    /// 値のある(`Some`)区間の個数
    pub total_num: usize,
    /// 値のある区間の長さの合計
    pub total_len: i64,
}

impl<T: Clone + PartialEq> Default for Intervals<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone + PartialEq> Intervals<T> {
    pub const LLIM: i64 = -(1 << 60);
    pub const RLIM: i64 = 1 << 60;

    pub fn new() -> Self {
        let dat = BTreeMap::from([(Self::LLIM, None), (Self::RLIM, None)]);
        Intervals {
            dat,
            total_num: 0,
            total_len: 0,
        }
    }

    fn start_of(&self, x: i64) -> (i64, &Option<T>) {
        let (&l, v) = self.dat.range(..=x).next_back().unwrap();
        (l, v)
    }

    fn next_key(&self, x: i64) -> i64 {
        *self.dat.range(x + 1..).next().unwrap().0
    }

    /// x を含む区間 (l, r, 値)。x は [LLIM, RLIM) の中であること。
    pub fn get(&self, x: i64) -> (i64, i64, Option<T>) {
        // 範囲外を端の区間に丸めると、間違った値を黙って返すことになるので止める
        assert!(Self::LLIM <= x && x < Self::RLIM, "Intervals::get: x = {x} が [LLIM, RLIM) の外");
        let (l, v) = self.start_of(x);
        (l, self.next_key(x), v.clone())
    }

    /// [L, R) と重なる区間を左から順に `f(l, r, 値)`(l, r は [L, R) に切り詰める)。
    pub fn enumerate_range(&self, lo: i64, hi: i64, mut f: impl FnMut(i64, i64, &Option<T>)) {
        assert!(Self::LLIM <= lo && lo <= hi && hi <= Self::RLIM);
        let mut l = self.start_of(lo).0;
        while l < hi {
            let r = self.next_key(l);
            f(l.max(lo), r.min(hi), &self.dat[&l]);
            l = r;
        }
    }

    /// [L, R) にかかる「値のある」区間だけを左から順に `f(l, r, &T)`(l, r は [L, R) に切り詰める)。
    /// `None` を読み飛ばすので、塗られた区間だけを数えたり足したりするときに `Option` を剥がさずに済む。
    pub fn for_each_in(&self, lo: i64, hi: i64, mut f: impl FnMut(i64, i64, &T)) {
        self.enumerate_range(lo, hi, |l, r, v| {
            if let Some(v) = v {
                f(l, r, v);
            }
        });
    }

    /// [L, R) の区間を `f(l, r, 値)` で見せながら取り除き、[L, R) を `None` にする。
    pub fn drain_range(&mut self, lo: i64, hi: i64, f: impl FnMut(i64, i64, Option<T>)) {
        self.drain_inner(lo, hi, f);
        self.merge_at(lo);
        self.merge_at(hi);
    }

    /// `drain_range` の本体。隣とまとめないので、`set` はこのあと hi の境目を使える。
    fn drain_inner(&mut self, lo: i64, hi: i64, mut f: impl FnMut(i64, i64, Option<T>)) {
        assert!(Self::LLIM <= lo && lo <= hi && hi <= Self::RLIM);
        if lo == hi {
            return;
        }
        // 端で区間を切る
        for p in [lo, hi] {
            let (l, v) = self.start_of(p);
            if l < p {
                let v = v.clone();
                self.total_num += v.is_some() as usize;
                self.dat.insert(p, v);
            }
        }
        let keys: Vec<i64> = self.dat.range(lo..hi).map(|(&k, _)| k).collect();
        for (i, &l) in keys.iter().enumerate() {
            let r = keys.get(i + 1).copied().unwrap_or(hi);
            let v = self.dat.remove(&l).unwrap();
            if v.is_some() {
                self.total_num -= 1;
                self.total_len -= r - l;
            }
            f(l, r, v);
        }
        self.dat.insert(lo, None);
    }

    /// [L, R) を値 t にする(`None` なら値を消す)。
    pub fn set(&mut self, lo: i64, hi: i64, t: Option<T>) {
        if lo == hi {
            return;
        }
        self.drain_inner(lo, hi, |_, _, _| {});
        if t.is_some() {
            self.total_num += 1;
            self.total_len += hi - lo;
        }
        self.dat.insert(lo, t);
        self.merge_at(lo);
        self.merge_at(hi);
    }

    /// p で始まる区間が左隣と同じ値なら1つにまとめる。
    fn merge_at(&mut self, p: i64) {
        if p == Self::LLIM || p == Self::RLIM || !self.dat.contains_key(&p) {
            return;
        }
        let (_, q) = self.dat.range(..p).next_back().unwrap();
        if *q == self.dat[&p] {
            if q.is_some() {
                self.total_num -= 1;
            }
            self.dat.remove(&p);
        }
    }
}
// endregion

// region: IntervalsFast requires=FastSet
/// `Intervals` の座標を [0, n) に限り、区間の始点を `FastSet` で持つ版。座標圧縮して使う。
pub struct IntervalsFast<T> {
    n: usize,
    dat: Vec<Option<T>>,
    ss: FastSet,
    pub total_num: usize,
    pub total_len: usize,
}

impl<T: Clone + PartialEq> IntervalsFast<T> {
    pub fn new(n: usize) -> Self {
        let mut ss = FastSet::new(n.max(1));
        ss.insert(0);
        IntervalsFast {
            n,
            dat: vec![None; n.max(1)],
            ss,
            total_num: 0,
            total_len: 0,
        }
    }

    fn start_of(&self, x: usize) -> usize {
        self.ss.prev(x).unwrap()
    }

    fn next_key(&self, x: usize) -> usize {
        self.ss.next(x + 1).unwrap_or(self.n).min(self.n)
    }

    pub fn get(&self, x: usize) -> (usize, usize, Option<T>) {
        assert!(x < self.n);
        let l = self.start_of(x);
        (l, self.next_key(x), self.dat[l].clone())
    }

    pub fn enumerate_range(&self, lo: usize, hi: usize, mut f: impl FnMut(usize, usize, &Option<T>)) {
        assert!(lo <= hi && hi <= self.n);
        if lo == hi {
            return;
        }
        let mut l = self.start_of(lo);
        while l < hi {
            let r = self.next_key(l);
            f(l.max(lo), r.min(hi), &self.dat[l]);
            l = r;
        }
    }

    pub fn drain_range(&mut self, lo: usize, hi: usize, f: impl FnMut(usize, usize, Option<T>)) {
        self.drain_inner(lo, hi, f);
        self.merge_at(lo);
        self.merge_at(hi);
    }

    /// `drain_range` の本体。隣とまとめないので、`set` はこのあと hi の境目を使える。
    fn drain_inner(&mut self, lo: usize, hi: usize, mut f: impl FnMut(usize, usize, Option<T>)) {
        assert!(lo <= hi && hi <= self.n);
        if lo == hi {
            return;
        }
        for p in [lo, hi] {
            if p == self.n {
                continue;
            }
            let l = self.start_of(p);
            if l < p {
                self.dat[p] = self.dat[l].clone();
                self.total_num += self.dat[p].is_some() as usize;
                self.ss.insert(p);
            }
        }
        let mut p = lo;
        while p < hi {
            let q = self.next_key(p);
            let v = self.dat[p].take();
            if v.is_some() {
                self.total_num -= 1;
                self.total_len -= q - p;
            }
            f(p, q, v);
            self.ss.remove(p);
            p = q;
        }
        self.ss.insert(lo);
    }

    pub fn set(&mut self, lo: usize, hi: usize, t: Option<T>) {
        if lo == hi {
            return;
        }
        self.drain_inner(lo, hi, |_, _, _| {});
        if t.is_some() {
            self.total_num += 1;
            self.total_len += hi - lo;
        }
        self.ss.insert(lo);
        self.dat[lo] = t;
        self.merge_at(lo);
        self.merge_at(hi);
    }

    fn merge_at(&mut self, p: usize) {
        if p == 0 || p >= self.n || !self.ss.contains(p) {
            return;
        }
        let q = self.start_of(p - 1);
        if self.dat[p] == self.dat[q] {
            if self.dat[p].is_some() {
                self.total_num -= 1;
            }
            self.dat[p] = None;
            self.ss.remove(p);
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    /// 配列の各位置の値から、(値のある極大区間の数, 値のある長さ)
    fn stats(a: &[Option<u8>]) -> (usize, usize) {
        let num = (0..a.len())
            .filter(|&i| a[i].is_some() && (i == 0 || a[i - 1] != a[i]))
            .count();
        (num, a.iter().filter(|v| v.is_some()).count())
    }

    #[test]
    fn for_each_in_and_get_out_of_range() {
        let mut s = 99u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as i64
        };
        let mut iv: Intervals<u8> = Intervals::new();
        let mut a = vec![None; 40];
        for _ in 0..500 {
            let (x, y) = (next(40), next(40));
            let (lo, hi) = (x.min(y), x.max(y));
            let t = if next(3) == 0 { None } else { Some(next(3) as u8) };
            iv.set(lo, hi, t);
            (lo..hi).for_each(|i| a[i as usize] = t);
            let (p, q) = (next(41), next(41));
            let (p, q) = (p.min(q), p.max(q));
            // 値のある部分の (座標, 値) を、区間を展開して素朴な配列と比べる
            let mut got = vec![];
            iv.for_each_in(p, q, |l, r, &v| (l..r).for_each(|i| got.push((i, v))));
            let want: Vec<(i64, u8)> = (p..q).filter_map(|i| a[i as usize].map(|v| (i, v))).collect();
            assert_eq!(got, want);
        }
        // 範囲の右端の 1 つ手前までは聞ける
        assert_eq!(iv.get(Intervals::<u8>::RLIM - 1).1, Intervals::<u8>::RLIM);
    }

    #[test]
    #[should_panic(expected = "Intervals::get")]
    fn get_out_of_range_panics() {
        let iv: Intervals<u8> = Intervals::new();
        iv.get(Intervals::<u8>::RLIM);
    }

    #[test]
    fn matches_naive_array() {
        let mut s = 1357u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as usize
        };
        // 配列の添字 i が座標 i - OFF。操作は [-20, 20) だけ、配列は1つ外側まで持つ
        const OFF: i64 = 21;
        let w = 42;
        let n = 30;
        let mut im: Intervals<u8> = Intervals::new();
        let mut fa: IntervalsFast<u8> = IntervalsFast::new(n);
        let mut a: Vec<Option<u8>> = vec![None; w];
        let mut b: Vec<Option<u8>> = vec![None; n];
        for _ in 0..3000 {
            let (x, y) = (next(40) as i64 - 20, next(40) as i64 - 20);
            let (lo, hi) = (x.min(y), x.max(y));
            let (p, q) = (next(n as u64 + 1), next(n as u64 + 1));
            let (pl, ph) = (p.min(q), p.max(q));
            let t = if next(3) == 0 { None } else { Some(next(3) as u8) };
            match next(3) {
                0 => {
                    let mut got = vec![];
                    im.drain_range(lo, hi, |l, r, v| got.push((l, r, v)));
                    let mut exp = vec![];
                    im_pieces(&a, lo, hi, OFF, &mut exp);
                    assert_eq!(got, exp);
                    (lo..hi).for_each(|i| a[(i + OFF) as usize] = None);
                    fa.drain_range(pl, ph, |_, _, _| {});
                    b[pl..ph].iter_mut().for_each(|v| *v = None);
                }
                _ => {
                    im.set(lo, hi, t);
                    (lo..hi).for_each(|i| a[(i + OFF) as usize] = t);
                    fa.set(pl, ph, t);
                    b[pl..ph].iter_mut().for_each(|v| *v = t);
                }
            }
            assert_eq!((im.total_num, im.total_len as usize), stats(&a));
            assert_eq!((fa.total_num, fa.total_len), stats(&b));

            // get: x を含む極大区間
            let x = next(40) as i64 - 20;
            let xi = (x + OFF) as usize;
            let (mut l, mut r) = (xi, xi + 1);
            while l > 0 && a[l - 1] == a[xi] {
                l -= 1;
            }
            while r < w && a[r] == a[xi] {
                r += 1;
            }
            let conv = |i: usize, edge: i64| {
                if (i == 0 && edge < 0) || (i == w && edge > 0) {
                    edge
                } else {
                    i as i64 - OFF
                }
            };
            assert_eq!(
                im.get(x),
                (conv(l, Intervals::<u8>::LLIM), conv(r, Intervals::<u8>::RLIM), a[xi])
            );

            let xb = next(n as u64);
            let (mut l, mut r) = (xb, xb + 1);
            while l > 0 && b[l - 1] == b[xb] {
                l -= 1;
            }
            while r < n && b[r] == b[xb] {
                r += 1;
            }
            assert_eq!(fa.get(xb), (l, r, b[xb]));

            // enumerate を展開すると配列に戻る
            let mut c = vec![None; w];
            im.enumerate_range(-OFF, w as i64 - OFF, |l, r, v| {
                (l..r).for_each(|i| c[(i + OFF) as usize] = *v)
            });
            assert_eq!(c, a);
            let mut d = vec![None; n];
            fa.enumerate_range(0, n, |l, r, v| d[l..r].iter_mut().for_each(|x| *x = *v));
            assert_eq!(d, b);
        }
    }

    /// 配列上で [lo, hi) を極大区間ごとに切った列
    fn im_pieces(a: &[Option<u8>], lo: i64, hi: i64, off: i64, out: &mut Vec<(i64, i64, Option<u8>)>) {
        let mut i = lo;
        while i < hi {
            let mut j = i + 1;
            while j < hi && a[(j + off) as usize] == a[(i + off) as usize] {
                j += 1;
            }
            out.push((i, j, a[(i + off) as usize]));
            i = j;
        }
    }
}
