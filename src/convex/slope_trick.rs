//! 移植元: https://maspypy.github.io/library/convex/slope_trick/slope_trick_0.hpp

use std::cmp::Reverse;
use std::collections::BinaryHeap;

// region: SlopeTrick
/// 傾きが整数で変わる下に凸な折れ線 f を、「傾きが変わる点」の2つのヒープで持つ。
/// 最小値とその区間 [l, r] を保ったまま、(a - x)+ や (x - a)+ を足せる。
pub struct SlopeTrick {
    que_l: BinaryHeap<i64>,
    que_r: BinaryHeap<Reverse<i64>>,
    add_l: i64,
    add_r: i64,
    /// 番兵の ∞ を足し引きしても壊れないように 128 bit で持つ。
    pub min_f: i128,
}

impl Default for SlopeTrick {
    fn default() -> Self {
        Self::new()
    }
}

impl SlopeTrick {
    const LMIN: i64 = -(1 << 60);
    const RMAX: i64 = 1 << 60;

    /// f(x) = 0。
    pub fn new() -> Self {
        Self {
            que_l: BinaryHeap::new(),
            que_r: BinaryHeap::new(),
            add_l: 0,
            add_r: 0,
            min_f: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.que_l.len() + self.que_r.len()
    }

    /// (最小値, 最小を取る区間の左端, 右端)。slope_trick_ext の get_min と順を揃えてある。端がなければ `-(1 << 60)` / `1 << 60`。
    pub fn get_min(&mut self) -> (i128, i64, i64) {
        (self.min_f, self.top_l(), self.top_r())
    }

    pub fn add_const(&mut self, a: i64) {
        self.min_f += a as i128;
    }

    /// a x + b を足す。$O(|a| \log N)$。
    pub fn add_linear(&mut self, a: i64, b: i64) {
        self.min_f += b as i128;
        for _ in 0..a.max(0) {
            let x = self.pop_l();
            self.min_f += x as i128;
            self.push_r(x);
        }
        for _ in 0..(-a).max(0) {
            let x = self.pop_r();
            self.min_f -= x as i128;
            self.push_l(x);
        }
    }

    /// max(a - x, 0) を足す。
    pub fn add_a_minus_x(&mut self, a: i64) {
        self.min_f += (a - self.top_r()).max(0) as i128;
        self.push_r(a);
        let x = self.pop_r();
        self.push_l(x);
    }

    /// max(x - a, 0) を足す。
    pub fn add_x_minus_a(&mut self, a: i64) {
        self.min_f += (self.top_l() - a).max(0) as i128;
        self.push_l(a);
        let x = self.pop_l();
        self.push_r(x);
    }

    /// |x - a| を足す。
    pub fn add_abs(&mut self, a: i64) {
        self.add_a_minus_x(a);
        self.add_x_minus_a(a);
    }

    /// 増加する側を消す。f(x) <- min_{y <= x} f(y)。
    pub fn clear_right(&mut self) {
        self.que_r.clear();
    }

    /// 減少する側を消す。f(x) <- min_{y >= x} f(y)。
    pub fn clear_left(&mut self) {
        self.que_l.clear();
    }

    /// f(x) <- f(x - a)。
    pub fn shift(&mut self, a: i64) {
        self.add_l += a;
        self.add_r += a;
    }

    /// f(x) <- min_{x - b <= y <= x - a} f(y)。
    pub fn sliding_window_minimum(&mut self, a: i64, b: i64) {
        assert!(a <= b);
        self.add_l += a;
        self.add_r += b;
    }

    /// f(x)。$O(N)$。
    pub fn eval(&self, x: i64) -> i128 {
        let mut y = self.min_f;
        for &l in &self.que_l {
            y += (l + self.add_l - x).max(0) as i128;
        }
        for &Reverse(r) in &self.que_r {
            y += (x - (r + self.add_r)).max(0) as i128;
        }
        y
    }

    fn push_r(&mut self, x: i64) {
        self.que_r.push(Reverse(x - self.add_r));
    }
    fn push_l(&mut self, x: i64) {
        self.que_l.push(x - self.add_l);
    }
    fn top_r(&mut self) -> i64 {
        if self.que_r.is_empty() {
            self.que_r.push(Reverse(Self::RMAX));
        }
        self.que_r.peek().unwrap().0 + self.add_r
    }
    fn top_l(&mut self) -> i64 {
        if self.que_l.is_empty() {
            self.que_l.push(Self::LMIN);
        }
        *self.que_l.peek().unwrap() + self.add_l
    }
    fn pop_r(&mut self) -> i64 {
        let res = self.top_r();
        self.que_r.pop();
        res
    }
    fn pop_l(&mut self) -> i64 {
        let res = self.top_l();
        self.que_l.pop();
        res
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    const W: i64 = 400;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    #[test]
    fn naive() {
        for _ in 0..500 {
            let mut st = SlopeTrick::new();
            // f[i] = f(i - W)。窓の端は shift でずれるので、中央だけ比べる
            let mut f = vec![0i128; (2 * W + 1) as usize];
            let at = |f: &Vec<i128>, x: i64| f[(x.clamp(-W, W) + W) as usize];
            for _ in 0..15 {
                let a = rnd(-30, 31);
                let old = f.clone();
                match rng(8) {
                    0 => {
                        st.add_const(a);
                        f.iter_mut().for_each(|v| *v += a as i128);
                    }
                    1 => {
                        st.add_a_minus_x(a);
                        (-W..=W).for_each(|x| f[(x + W) as usize] += (a - x).max(0) as i128);
                    }
                    2 => {
                        st.add_x_minus_a(a);
                        (-W..=W).for_each(|x| f[(x + W) as usize] += (x - a).max(0) as i128);
                    }
                    3 => {
                        st.add_abs(a);
                        (-W..=W).for_each(|x| f[(x + W) as usize] += (x - a).abs() as i128);
                    }
                    4 => {
                        st.clear_right();
                        for i in 1..f.len() {
                            f[i] = f[i].min(f[i - 1]);
                        }
                    }
                    5 => {
                        st.clear_left();
                        for i in (0..f.len() - 1).rev() {
                            f[i] = f[i].min(f[i + 1]);
                        }
                    }
                    6 => {
                        let s = rnd(-5, 6);
                        st.shift(s);
                        (-W..=W).for_each(|x| f[(x + W) as usize] = at(&old, x - s));
                    }
                    _ => {
                        let (p, q) = (rnd(-5, 6), rnd(-5, 6));
                        let (p, q) = (p.min(q), p.max(q));
                        st.sliding_window_minimum(p, q);
                        (-W..=W)
                            .for_each(|x| f[(x + W) as usize] = (x - q..=x - p).map(|y| at(&old, y)).min().unwrap());
                    }
                }
                for x in -100..=100 {
                    assert_eq!(st.eval(x), at(&f, x));
                }
                let (m, l, r) = st.get_min();
                assert_eq!(m, *f.iter().min().unwrap());
                for x in -100..=100 {
                    assert_eq!(at(&f, x) == m, l <= x && x <= r);
                }
            }
        }
    }

    #[test]
    fn linear() {
        for _ in 0..300 {
            let mut st = SlopeTrick::new();
            let mut f = vec![0i128; 201];
            for _ in 0..10 {
                let (a, b) = (rnd(-3, 4), rnd(-50, 51));
                match rng(3) {
                    0 => {
                        st.add_linear(a, b);
                        (-100..=100).for_each(|x| f[(x + 100) as usize] += (a * x + b) as i128);
                    }
                    1 => {
                        st.add_abs(b);
                        (-100..=100).for_each(|x| f[(x + 100) as usize] += (x - b).abs() as i128);
                    }
                    _ => {
                        st.add_x_minus_a(b);
                        (-100i64..=100).for_each(|x| f[(x + 100) as usize] += (x - b).max(0) as i128);
                    }
                }
                for x in -100..=100 {
                    assert_eq!(st.eval(x), f[(x + 100) as usize]);
                }
            }
        }
    }
}
