//! 移植元: https://maspypy.github.io/library/convex/cht_monotone.hpp
//!         https://maspypy.github.io/library/convex/cht.hpp

use std::cell::Cell;
use std::collections::{BTreeSet, VecDeque};

// region: ChtMonotone
/// 傾きが単調な順に直線 y = a x + b を足し、点 x での最小値(`IS_MIN = false` なら最大値)を求める。
/// 直線は両端のどちらかに足す(今ある傾きすべて以上か、すべて以下)。
pub struct ChtMonotoneOf<T, const IS_MIN: bool> {
    h: VecDeque<(T, T, usize)>,
    nxt_idx: usize,
}

/// 整数の直線。不要な直線の判定は 128 bit の掛け算で厳密に行う。
pub type ChtMonotone<const IS_MIN: bool> = ChtMonotoneOf<i64, IS_MIN>;
/// 浮動小数の直線。判定は f64 の掛け算なので、ほぼ同じ直線では誤差が出る。
pub type ChtMonotoneF64<const IS_MIN: bool> = ChtMonotoneOf<f64, IS_MIN>;

/// `ChtMonotoneOf` に載せられる値。
pub trait ChtValue:
    Copy
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Neg<Output = Self>
{
    /// p * q >= r * s か。
    fn mul_ge(p: Self, q: Self, r: Self, s: Self) -> bool;
}

impl ChtValue for i64 {
    #[inline]
    fn mul_ge(p: i64, q: i64, r: i64, s: i64) -> bool {
        p as i128 * q as i128 >= r as i128 * s as i128
    }
}

impl ChtValue for f64 {
    #[inline]
    fn mul_ge(p: f64, q: f64, r: f64, s: f64) -> bool {
        p * q >= r * s
    }
}

impl<T, const IS_MIN: bool> Default for ChtMonotoneOf<T, IS_MIN> {
    fn default() -> Self {
        Self {
            h: VecDeque::new(),
            nxt_idx: 0,
        }
    }
}

impl<T: ChtValue, const IS_MIN: bool> ChtMonotoneOf<T, IS_MIN> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.h.is_empty()
    }

    pub fn clear(&mut self) {
        self.h.clear();
    }

    /// 真ん中の b が不要か。元は long double の割り算で比べるが、ここは掛け算で比べる(整数なら厳密)。
    #[inline]
    fn check(a: (T, T, usize), b: (T, T, usize), c: (T, T, usize)) -> bool {
        T::mul_ge(b.0 - a.0, c.1 - b.1, b.1 - a.1, c.0 - b.0)
    }

    /// 直線を足し、付けた番号(足した順、0 始まり)を返す。
    pub fn add(&mut self, a: T, b: T) -> usize {
        let idx = self.nxt_idx;
        self.nxt_idx += 1;
        self.add_with_idx(a, b, idx);
        idx
    }

    /// 番号を指定して直線を足す。
    pub fn add_with_idx(&mut self, a: T, b: T, idx: usize) {
        let (a, b) = if IS_MIN { (a, b) } else { (-a, -b) };
        let l = (a, b, idx);
        let Some(&front) = self.h.front() else {
            self.h.push_front(l);
            return;
        };
        if front.0 <= a {
            if front.0 == a {
                if front.1 <= b {
                    return;
                }
                self.h.pop_front();
            }
            while self.h.len() >= 2 && Self::check(l, self.h[0], self.h[1]) {
                self.h.pop_front();
            }
            self.h.push_front(l);
        } else {
            let back = *self.h.back().unwrap();
            assert!(a <= back.0);
            if back.0 == a {
                if back.1 <= b {
                    return;
                }
                self.h.pop_back();
            }
            while self.h.len() >= 2 && Self::check(self.h[self.h.len() - 2], self.h[self.h.len() - 1], l) {
                self.h.pop_back();
            }
            self.h.push_back(l);
        }
    }

    #[inline]
    fn get_y(l: (T, T, usize), x: T) -> T {
        l.0 * x + l.1
    }

    #[inline]
    fn out(l: (T, T, usize), x: T) -> (T, usize) {
        let y = Self::get_y(l, x);
        (if IS_MIN { y } else { -y }, l.2)
    }

    /// 点 x での (最適値, 直線の番号)。二分探索。
    pub fn query(&self, x: T) -> (T, usize) {
        assert!(!self.is_empty());
        let (mut l, mut r) = (-1isize, self.h.len() as isize - 1);
        while l + 1 < r {
            let m = (l + r) >> 1;
            if Self::get_y(self.h[m as usize], x) >= Self::get_y(self.h[m as usize + 1], x) {
                l = m;
            } else {
                r = m;
            }
        }
        Self::out(self.h[r as usize], x)
    }

    /// x が広義単調増加で聞かれるときの `query`。不要になった直線を前から捨てる。
    pub fn query_monotone_inc(&mut self, x: T) -> (T, usize) {
        assert!(!self.is_empty());
        while self.h.len() >= 2 && Self::get_y(self.h[0], x) >= Self::get_y(self.h[1], x) {
            self.h.pop_front();
        }
        Self::out(self.h[0], x)
    }

    /// x が広義単調減少で聞かれるときの `query`。不要になった直線を後ろから捨てる。
    pub fn query_monotone_dec(&mut self, x: T) -> (T, usize) {
        assert!(!self.is_empty());
        while self.h.len() >= 2 && Self::get_y(self.h[self.h.len() - 1], x) >= Self::get_y(self.h[self.h.len() - 2], x)
        {
            self.h.pop_back();
        }
        Self::out(self.h[self.h.len() - 1], x)
    }
}
// endregion

// region: LineContainer
const LC_INF: i64 = i64::MAX;

/// 集合の中の直線。p は「この直線が最大になる x の右端」。
/// `q = true` は検索用の鍵で、そのとき p に評価点を入れて p どうしで比べる。
struct LcLine {
    k: i64,
    m: i64,
    p: Cell<i64>,
    q: bool,
}

impl LcLine {
    fn key(k: i64) -> Self {
        Self {
            k,
            m: 0,
            p: Cell::new(0),
            q: false,
        }
    }
}

impl PartialEq for LcLine {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for LcLine {}
impl PartialOrd for LcLine {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for LcLine {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        if self.q || o.q {
            self.p.get().cmp(&o.p.get())
        } else {
            self.k.cmp(&o.k)
        }
    }
}

/// 直線 y = k x + m を好きな順に足し、点 x での最小値(`MINIMIZE = false` なら最大値)を求める。
#[derive(Default)]
pub struct LineContainer<const MINIMIZE: bool> {
    set: BTreeSet<LcLine>,
}

pub type ChtMin = LineContainer<true>;
pub type ChtMax = LineContainer<false>;

impl<const MINIMIZE: bool> LineContainer<MINIMIZE> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    pub fn clear(&mut self) {
        self.set.clear();
    }

    /// 床割り算。Rust の `/` は 0 方向への丸めなので、交点の x が負のときに 1 ずれて、範囲の境目を取り違える。
    #[inline]
    fn div(a: i64, b: i64) -> i64 {
        a / b - ((a ^ b) < 0 && a % b != 0) as i64
    }

    pub fn add(&mut self, k: i64, m: i64) {
        let (k, m) = if MINIMIZE { (-k, -m) } else { (k, m) };
        if let Some(e) = self.set.get(&LcLine::key(k)) {
            if e.m >= m {
                return;
            }
            self.set.remove(&LcLine::key(k));
        }
        // 右隣 z のうち、新しい直線に隠れるものを消す。py は新しい直線の p
        let (z, py) = loop {
            let Some(z) = self
                .set
                .range((std::ops::Bound::Excluded(LcLine::key(k)), std::ops::Bound::Unbounded))
                .next()
            else {
                break (None, LC_INF);
            };
            let p = Self::div(z.m - m, k - z.k);
            if p < z.p.get() {
                break (Some((z.k, z.m)), p);
            }
            let zk = z.k;
            self.set.remove(&LcLine::key(zk));
        };
        let Some(x) = self.set.range(..LcLine::key(k)).next_back() else {
            self.set.insert(LcLine {
                k,
                m,
                p: Cell::new(py),
                q: false,
            });
            return;
        };
        let (xk, xm) = (x.k, x.m);
        let px = Self::div(m - xm, xk - k);
        // right は、これから左へ見ていく直線たちの右隣(新しい直線か、それが隠れるなら z)
        let (right, mut yk, mut yp);
        if px >= py {
            let np = match z {
                Some((zk, zm)) => Self::div(zm - xm, xk - zk),
                None => LC_INF,
            };
            x.p.set(np);
            (right, yk, yp) = (z, xk, np);
        } else {
            x.p.set(px);
            self.set.insert(LcLine {
                k,
                m,
                p: Cell::new(py),
                q: false,
            });
            (right, yk, yp) = (Some((k, m)), xk, px);
        }
        // 左側で隠れた直線を消していく
        loop {
            let Some(x) = self.set.range(..LcLine::key(yk)).next_back() else {
                break;
            };
            if x.p.get() < yp {
                break;
            }
            let xk = x.k;
            let np = match right {
                Some((rk, rm)) => Self::div(rm - x.m, xk - rk),
                None => LC_INF,
            };
            x.p.set(np);
            self.set.remove(&LcLine::key(yk));
            (yk, yp) = (xk, np);
        }
    }

    /// 点 x での最適値。
    pub fn query(&self, x: i64) -> i64 {
        assert!(!self.is_empty());
        let key = LcLine {
            k: 0,
            m: 0,
            p: Cell::new(x),
            q: true,
        };
        let l = self.set.range(key..).next().unwrap();
        let v = l.k * x + l.m;
        if MINIMIZE { -v } else { v }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn best<const IS_MIN: bool>(lines: &[(i64, i64)], x: i64) -> i64 {
        let it = lines.iter().map(|&(a, b)| a * x + b);
        if IS_MIN { it.min().unwrap() } else { it.max().unwrap() }
    }

    fn run_monotone<const IS_MIN: bool>() {
        for _ in 0..300 {
            let n = 1 + rng(30) as usize;
            let mut cht = ChtMonotone::<IS_MIN>::new();
            let mut lines = Vec::new();
            let (mut lo, mut hi) = (0, 0);
            for i in 0..n {
                let b = rnd(-100, 101);
                let a = if i == 0 {
                    0
                } else if rng(2) == 0 {
                    lo -= rnd(0, 4);
                    lo
                } else {
                    hi += rnd(0, 4);
                    hi
                };
                assert_eq!(cht.add(a, b), i);
                lines.push((a, b));
                let x = rnd(-50, 51);
                let (v, id) = cht.query(x);
                assert_eq!(v, best::<IS_MIN>(&lines, x));
                assert_eq!(lines[id].0 * x + lines[id].1, v);
            }
            let mut c2 = ChtMonotone::<IS_MIN>::new();
            for &(a, b) in &lines {
                c2.add(a, b);
            }
            if rng(2) == 0 {
                for x in -50..=50 {
                    assert_eq!(cht.query_monotone_inc(x).0, best::<IS_MIN>(&lines, x));
                }
            } else {
                for x in (-50..=50).rev() {
                    assert_eq!(c2.query_monotone_dec(x).0, best::<IS_MIN>(&lines, x));
                }
            }
        }
    }

    #[test]
    fn monotone_f64_matches_i64() {
        for _ in 0..300 {
            let (mut c, mut f) = (ChtMonotone::<true>::new(), ChtMonotoneF64::<true>::new());
            let (mut lo, mut hi) = (0, 0);
            for i in 0..30 {
                let b = rnd(-100, 101);
                let a = if i == 0 {
                    0
                } else if rng(2) == 0 {
                    lo -= rnd(0, 4);
                    lo
                } else {
                    hi += rnd(0, 4);
                    hi
                };
                c.add(a, b);
                f.add(a as f64, b as f64);
                let x = rnd(-50, 51);
                assert_eq!(c.query(x).0 as f64, f.query(x as f64).0);
            }
        }
    }

    #[test]
    fn monotone_naive() {
        run_monotone::<true>();
        run_monotone::<false>();
    }

    fn run_container<const MINIMIZE: bool>() {
        for _ in 0..300 {
            let n = 1 + rng(40) as usize;
            let r = [3, 20, 1000][rng(3) as usize];
            let mut cht = LineContainer::<MINIMIZE>::new();
            let mut lines = Vec::new();
            for _ in 0..n {
                let (k, m) = (rnd(-r, r + 1), rnd(-r * 5, r * 5 + 1));
                cht.add(k, m);
                lines.push((k, m));
                for _ in 0..5 {
                    let x = rnd(-60, 61);
                    assert_eq!(cht.query(x), best::<MINIMIZE>(&lines, x));
                }
            }
        }
    }

    #[test]
    fn container_naive() {
        run_container::<true>();
        run_container::<false>();
    }
}
