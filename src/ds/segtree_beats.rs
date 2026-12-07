//! 移植元: https://maspypy.github.io/library/ds/segtree/segtree_beats.hpp
//!         https://maspypy.github.io/library/ds/segtree/beats_summinmax_chminchmax.hpp

use crate::alg::monoid::AddChminChmax;
use ac_library::Monoid;

// region: SegtreeBeats
/// Segtree Beats に載せる「値のモノイド」「作用のモノイド」「作用のしかた」。
/// `act` がノードにまとめて作用できないとき(C++ の `fail`)は `None` を返し、子へ降りて計算し直す。
pub trait BeatsAct {
    type M: Monoid;
    type F: Monoid<S: PartialEq>;
    /// 長さ `len` の区間の値 `x` に作用 `f` をかける。まとめてできなければ `None`。
    fn act(x: &<Self::M as Monoid>::S, f: &<Self::F as Monoid>::S, len: usize) -> Option<<Self::M as Monoid>::S>;
}

type S<B> = <<B as BeatsAct>::M as Monoid>::S;
type F<B> = <<B as BeatsAct>::F as Monoid>::S;

/// 遅延セグ木で、ノードにまとめて作用できないときだけ子へ降りる版(Segtree Beats)。
/// 区間 chmin / chmax と区間和のように、普通の遅延セグ木では作用を合成できない組み合わせを扱う。
pub struct SegtreeBeats<B: BeatsAct> {
    n: usize,
    log: u32,
    size: usize,
    dat: Vec<S<B>>,
    laz: Vec<F<B>>,
}

impl<B: BeatsAct> From<Vec<S<B>>> for SegtreeBeats<B> {
    fn from(v: Vec<S<B>>) -> Self {
        let n = v.len();
        let size = n.next_power_of_two();
        let log = size.trailing_zeros();
        let mut dat = vec![B::M::identity(); 2 * size];
        for (i, x) in v.into_iter().enumerate() {
            dat[size + i] = x;
        }
        let mut t = SegtreeBeats {
            n,
            log,
            size,
            dat,
            laz: vec![B::F::identity(); size],
        };
        for k in (1..size).rev() {
            t.update(k);
        }
        t
    }
}

impl<B: BeatsAct> SegtreeBeats<B> {
    fn update(&mut self, k: usize) {
        self.dat[k] = B::M::binary_operation(&self.dat[2 * k], &self.dat[2 * k + 1]);
    }

    fn apply_at(&mut self, k: usize, f: &F<B>) {
        let len = 1 << (self.log - k.ilog2());
        match B::act(&self.dat[k], f, len) {
            Some(x) => {
                self.dat[k] = x;
                if k < self.size {
                    self.laz[k] = B::F::binary_operation(&self.laz[k], f);
                }
            }
            None => {
                // 葉では必ずまとめて作用できるはず
                assert!(k < self.size, "act が葉で失敗した");
                self.laz[k] = B::F::binary_operation(&self.laz[k], f);
                self.push(k);
                self.update(k);
            }
        }
    }

    fn push(&mut self, k: usize) {
        if self.laz[k] == B::F::identity() {
            return;
        }
        let f = std::mem::replace(&mut self.laz[k], B::F::identity());
        self.apply_at(2 * k, &f);
        self.apply_at(2 * k + 1, &f);
    }

    fn push_path(&mut self, l: usize, r: usize) {
        for i in (1..=self.log).rev() {
            if (l >> i) << i != l {
                self.push(l >> i);
            }
            if (r >> i) << i != r {
                self.push((r - 1) >> i);
            }
        }
    }

    pub fn set(&mut self, p: usize, x: S<B>) {
        assert!(p < self.n);
        let p = p + self.size;
        for i in (1..=self.log).rev() {
            self.push(p >> i);
        }
        self.dat[p] = x;
        for i in 1..=self.log {
            self.update(p >> i);
        }
    }

    pub fn get(&mut self, p: usize) -> S<B> {
        self.prod(p, p + 1)
    }

    pub fn prod(&mut self, l: usize, r: usize) -> S<B> {
        assert!(l <= r && r <= self.n);
        if l == r {
            return B::M::identity();
        }
        let (mut l, mut r) = (l + self.size, r + self.size);
        self.push_path(l, r);
        let (mut xl, mut xr) = (B::M::identity(), B::M::identity());
        while l < r {
            if l & 1 == 1 {
                xl = B::M::binary_operation(&xl, &self.dat[l]);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                xr = B::M::binary_operation(&self.dat[r], &xr);
            }
            l >>= 1;
            r >>= 1;
        }
        B::M::binary_operation(&xl, &xr)
    }

    pub fn all_prod(&self) -> S<B> {
        self.dat[1].clone()
    }

    pub fn apply(&mut self, l: usize, r: usize, f: F<B>) {
        assert!(l <= r && r <= self.n);
        if l == r {
            return;
        }
        let (l0, r0) = (l + self.size, r + self.size);
        self.push_path(l0, r0);
        let (mut l, mut r) = (l0, r0);
        while l < r {
            if l & 1 == 1 {
                self.apply_at(l, &f);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                self.apply_at(r, &f);
            }
            l >>= 1;
            r >>= 1;
        }
        for i in 1..=self.log {
            if (l0 >> i) << i != l0 {
                self.update(l0 >> i);
            }
            if (r0 >> i) << i != r0 {
                self.update((r0 - 1) >> i);
            }
        }
    }
}
// endregion

// region: BeatsSumMinMax requires=SegtreeBeats,AddChminChmax
/// 区間の (和, 最小, 最大, 最小の個数, 最大の個数, 2番目に小さい値, 2番目に大きい値)。
/// 値が1種類しかないとき `min2 = max`, `max2 = min`(C++ と同じ。∞ の番兵を使わずに済む)。
/// 空区間は外側の `Option` で `None`。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SumMinMaxNode {
    pub sum: i64,
    pub min: i64,
    pub max: i64,
    pub minc: i64,
    pub maxc: i64,
    pub min2: i64,
    pub max2: i64,
}

pub struct SumMinMaxMonoid;

impl Monoid for SumMinMaxMonoid {
    type S = Option<SumMinMaxNode>;
    fn identity() -> Self::S {
        None
    }
    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        let (x, y) = match (a, b) {
            (Some(x), Some(y)) => (x, y),
            (x, None) => return *x,
            (None, y) => return *y,
        };
        let (mn, mx) = (x.min.min(y.min), x.max.max(y.max));
        let minc = if x.min == mn { x.minc } else { 0 } + if y.min == mn { y.minc } else { 0 };
        let maxc = if x.max == mx { x.maxc } else { 0 } + if y.max == mx { y.maxc } else { 0 };
        let mut min2 = mx;
        for v in [x.min, x.min2, y.min, y.min2] {
            if mn < v && v < min2 {
                min2 = v;
            }
        }
        let mut max2 = mn;
        for v in [x.max, x.max2, y.max, y.max2] {
            if mx > v && v > max2 {
                max2 = v;
            }
        }
        Some(SumMinMaxNode {
            sum: x.sum + y.sum,
            min: mn,
            max: mx,
            minc,
            maxc,
            min2,
            max2,
        })
    }
}

pub struct SumMinMaxChminChmax;

impl BeatsAct for SumMinMaxChminChmax {
    type M = SumMinMaxMonoid;
    type F = AddChminChmax<i64>;

    fn act(
        x: &Option<SumMinMaxNode>,
        f: &(i64, Option<i64>, Option<i64>),
        len: usize,
    ) -> Option<Option<SumMinMaxNode>> {
        let Some(mut x) = *x else { return Some(None) };
        let (add, mi, ma) = *f;
        let cnt = len as i64;
        x.sum += cnt * add;
        x.min += add;
        x.max += add;
        x.min2 += add;
        x.max2 += add;
        if mi.is_none() && ma.is_none() {
            return Some(Some(x));
        }
        let clamp = |v: i64| {
            let v = mi.map_or(v, |m| v.min(m));
            ma.map_or(v, |m| v.max(m))
        };
        let (before_min, before_max) = (x.min, x.max);
        x.min = clamp(x.min);
        x.max = clamp(x.max);
        if x.min == x.max {
            x.sum = x.max * cnt;
            x.max2 = x.max;
            x.min2 = x.max;
            x.maxc = cnt;
            x.minc = cnt;
        } else if x.max2 <= x.min {
            x.max2 = x.min;
            x.min2 = x.max;
            x.minc = cnt - x.maxc;
            x.sum = x.max * x.maxc + x.min * x.minc;
        } else if x.min2 >= x.max {
            x.max2 = x.min;
            x.min2 = x.max;
            x.maxc = cnt - x.minc;
            x.sum = x.max * x.maxc + x.min * x.minc;
        } else if x.min < x.min2 && x.max > x.max2 {
            x.sum += (x.min - before_min) * x.minc + (x.max - before_max) * x.maxc;
        } else {
            return None;
        }
        Some(Some(x))
    }
}

/// 区間 chmin・区間 chmax・区間加算をしながら、区間の和・最小・最大を答える(i64)。
pub struct BeatsSumMinMax {
    seg: SegtreeBeats<SumMinMaxChminChmax>,
}

impl BeatsSumMinMax {
    fn node(x: i64) -> Option<SumMinMaxNode> {
        Some(SumMinMaxNode {
            sum: x,
            min: x,
            max: x,
            minc: 1,
            maxc: 1,
            min2: x,
            max2: x,
        })
    }

    pub fn new(a: &[i64]) -> Self {
        BeatsSumMinMax {
            seg: a.iter().map(|&x| Self::node(x)).collect::<Vec<_>>().into(),
        }
    }

    pub fn set(&mut self, i: usize, x: i64) {
        self.seg.set(i, Self::node(x));
    }

    /// [l, r) の (和, 最小, 最大)。空なら `None`。
    pub fn prod(&mut self, l: usize, r: usize) -> Option<(i64, i64, i64)> {
        self.seg.prod(l, r).map(|e| (e.sum, e.min, e.max))
    }

    pub fn chmin(&mut self, l: usize, r: usize, x: i64) {
        self.seg.apply(l, r, (0, Some(x), None));
    }

    pub fn chmax(&mut self, l: usize, r: usize, x: i64) {
        self.seg.apply(l, r, (0, None, Some(x)));
    }

    pub fn add(&mut self, l: usize, r: usize, x: i64) {
        self.seg.apply(l, r, (x, None, None));
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_naive() {
        let mut s = 424242u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        for n in [1usize, 2, 5, 37, 64] {
            let mut a: Vec<i64> = (0..n).map(|_| next(41) as i64 - 20).collect();
            let mut b = BeatsSumMinMax::new(&a);
            for _ in 0..3000 {
                let (p, q) = (next(n as u64 + 1) as usize, next(n as u64 + 1) as usize);
                let (l, r) = (p.min(q), p.max(q));
                let x = next(41) as i64 - 20;
                match next(5) {
                    0 => {
                        b.chmin(l, r, x);
                        a[l..r].iter_mut().for_each(|v| *v = (*v).min(x));
                    }
                    1 => {
                        b.chmax(l, r, x);
                        a[l..r].iter_mut().for_each(|v| *v = (*v).max(x));
                    }
                    2 => {
                        b.add(l, r, x);
                        a[l..r].iter_mut().for_each(|v| *v += x);
                    }
                    3 => {
                        let i = next(n as u64) as usize;
                        b.set(i, x);
                        a[i] = x;
                    }
                    _ => {}
                }
                let (p, q) = (next(n as u64 + 1) as usize, next(n as u64 + 1) as usize);
                let (l, r) = (p.min(q), p.max(q));
                let w = &a[l..r];
                let want =
                    (!w.is_empty()).then(|| (w.iter().sum(), *w.iter().min().unwrap(), *w.iter().max().unwrap()));
                assert_eq!(b.prod(l, r), want);
            }
        }
    }
}
