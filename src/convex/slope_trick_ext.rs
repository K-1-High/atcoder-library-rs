//! 移植元: https://maspypy.github.io/library/convex/slope_trick/slope_trick_1.hpp
//!         https://maspypy.github.io/library/convex/slope_trick/slope_trick_super.hpp

use crate::ds::double_ended_queue::DoubleEndedQueueConstAdd;
use crate::ds::splay::SplayTree;
use ac_library::{MapMonoid, Monoid};

// region: SlopeTrick1 requires=DoubleEndedQueueConstAdd
/// 定義域が閉区間 [x0, x1] の slope trick。傾きが整数で変わる下に凸な折れ線を
/// f(x) = min_f + Σ_{l ∈ que_l} (l - x)+ + Σ_{r ∈ que_r} (x - r)+ の形で持つ。
/// 定義域の両端も `que_l` / `que_r` に入れてあり、どちらも空にならない。
///
/// 元の実装は `add_linear` で要素を2回取り出す、`add` が右側のヒープを足さない、など未完成の箇所がある。
/// ここでは式どおりに直し、`restrict_domain` は最小点が範囲の外にあっても使えるようにした。
#[derive(Clone, Debug)]
pub struct SlopeTrick1 {
    que_l: DoubleEndedQueueConstAdd,
    que_r: DoubleEndedQueueConstAdd,
    pub min_f: i128,
}

impl SlopeTrick1 {
    /// [l, r] で y = a x + b。$O(|a|)$。
    pub fn segment_func(l: i64, r: i64, a: i64, b: i64) -> Self {
        assert!(l <= r);
        let mut f = Self {
            que_l: DoubleEndedQueueConstAdd::new(),
            que_r: DoubleEndedQueueConstAdd::new(),
            min_f: 0,
        };
        if a >= 0 {
            f.min_f = a as i128 * l as i128 + b as i128;
            f.que_l.push(l);
            for _ in 0..a {
                f.que_r.push(l);
            }
            f.que_r.push(r);
        } else {
            f.min_f = a as i128 * r as i128 + b as i128;
            f.que_r.push(r);
            for _ in 0..-a {
                f.que_l.push(r);
            }
            f.que_l.push(l);
        }
        f
    }

    pub fn len(&self) -> usize {
        self.que_l.len() + self.que_r.len()
    }

    /// 定義域 (x0, x1)。
    pub fn domain(&self) -> (i64, i64) {
        (self.que_l.min().unwrap(), self.que_r.max().unwrap())
    }

    /// $O(N)$。
    pub fn eval(&self, x: i64) -> i128 {
        let (x0, x1) = self.domain();
        assert!(x0 <= x && x <= x1);
        self.min_f
            + self.que_l.iter().map(|l| (l - x).max(0) as i128).sum::<i128>()
            + self.que_r.iter().map(|r| (x - r).max(0) as i128).sum::<i128>()
    }

    /// 定義域を [l, r] との共通部分に狭める(共通部分は空でないこと)。
    pub fn restrict_domain(&mut self, l: i64, r: i64) {
        let (x0, x1) = self.domain();
        let (l, r) = (l.max(x0), r.min(x1));
        assert!(l <= r);
        while self.que_l.min().is_some_and(|x| x <= l) {
            self.que_l.pop_min();
        }
        while self.que_r.max().is_some_and(|x| x >= r) {
            self.que_r.pop_max();
        }
        // l より左で折れる (x - p)+ は、範囲内では (l - p) + (x - l)+ になる
        let mut k = 0;
        while let Some(p) = self.que_r.min().filter(|&p| p < l) {
            self.que_r.pop_min();
            self.min_f += (l - p) as i128;
            k += 1;
        }
        for _ in 0..k {
            self.que_r.push(l);
        }
        let mut k = 0;
        while let Some(p) = self.que_l.max().filter(|&p| p > r) {
            self.que_l.pop_max();
            self.min_f += (p - r) as i128;
            k += 1;
        }
        for _ in 0..k {
            self.que_l.push(r);
        }
        self.que_l.push(l);
        self.que_r.push(r);
    }

    /// a x + b を足す。$O(|a| \log N)$。
    pub fn add_linear(&mut self, mut a: i64, b: i64) {
        let (x0, x1) = self.domain();
        self.min_f += b as i128;
        while a > 0 {
            let x = self.que_l.pop_max().unwrap();
            self.min_f += x as i128;
            self.que_r.push(x);
            if self.que_l.is_empty() {
                self.que_l.push(x0);
            }
            a -= 1;
        }
        while a < 0 {
            let x = self.que_r.pop_min().unwrap();
            self.min_f -= x as i128;
            self.que_l.push(x);
            if self.que_r.is_empty() {
                self.que_r.push(x1);
            }
            a += 1;
        }
    }

    /// (a - x)+ を足す。
    pub fn add_a_minus_x(&mut self, a: i64) {
        let (x0, x1) = self.domain();
        if a <= x0 {
            return;
        }
        if x1 <= a {
            return self.add_linear(-1, a);
        }
        let x = self.que_r.min().unwrap();
        self.min_f += (a - x).max(0) as i128;
        if a <= x {
            self.que_l.push(a);
        } else {
            self.que_r.pop_min();
            self.que_l.push(x);
            self.que_r.push(a);
        }
    }

    /// (x - a)+ を足す。
    pub fn add_x_minus_a(&mut self, a: i64) {
        let (x0, x1) = self.domain();
        if a <= x0 {
            return self.add_linear(1, -a);
        }
        if x1 <= a {
            return;
        }
        let x = self.que_l.max().unwrap();
        self.min_f += (x - a).max(0) as i128;
        if a >= x {
            self.que_r.push(a);
        } else {
            self.que_l.pop_max();
            self.que_r.push(x);
            self.que_l.push(a);
        }
    }

    /// |x - a| を足す。
    pub fn add_abs(&mut self, a: i64) {
        self.add_a_minus_x(a);
        self.add_x_minus_a(a);
    }

    /// 最小点より右を平らにする(f(x) ← min_{y <= x} f(y))。
    pub fn clear_inc(&mut self) {
        let x1 = self.domain().1;
        self.que_r.clear();
        self.que_r.push(x1);
    }

    /// g を足す。定義域は共通部分になる(空でないこと)。要素の少ない方を多い方へ入れる。
    pub fn add(&mut self, mut g: Self) {
        let ((a0, a1), (b0, b1)) = (self.domain(), g.domain());
        let (x0, x1) = (a0.max(b0), a1.min(b1));
        assert!(x0 <= x1);
        if self.len() < g.len() {
            std::mem::swap(self, &mut g);
        }
        self.restrict_domain(x0, x1);
        self.min_f += g.min_f;
        for l in g.que_l.iter() {
            self.add_a_minus_x(l);
        }
        for r in g.que_r.iter() {
            self.add_x_minus_a(r);
        }
    }

    /// (最小値, 最小を取る区間の左端, 右端)。
    pub fn get_min(&self) -> (i128, i64, i64) {
        (self.min_f, self.que_l.max().unwrap(), self.que_r.min().unwrap())
    }
}
// endregion

// region: SlopeTrickSuper requires=SplayTree
/// 傾きの変化点 (a の和, x a の和, x)。x は1点のときだけ意味を持つ。
pub struct StsMonoid;
impl Monoid for StsMonoid {
    type S = (i64, i64, i64);
    fn identity() -> Self::S {
        (0, 0, i64::MIN)
    }
    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        (a.0 + b.0, a.1 + b.1, a.2.max(b.2))
    }
}

/// x 座標への一様な加算。
pub struct StsAct;
impl MapMonoid for StsAct {
    type M = StsMonoid;
    type F = i64;
    fn identity_map() -> i64 {
        0
    }
    fn mapping(f: &i64, x: &(i64, i64, i64)) -> (i64, i64, i64) {
        (x.0, x.1 + f * x.0, x.2.wrapping_add(*f))
    }
    fn composition(f: &i64, g: &i64) -> i64 {
        f + g
    }
}

/// `SlopeTrickSuper` が扱う下に凸な折れ線。定義域は閉区間 [x0, x1]、左端での値 y0 と傾き a0、
/// それより右の傾きの変化点を splay 木で持つ。定義域が空のときは x0 > x1。
#[derive(Debug)]
pub struct SlopeFunc {
    root: Option<u32>,
    pub x0: i64,
    pub x1: i64,
    pub a0: i64,
    pub y0: i64,
}

/// 傾きも座標も整数の下に凸な折れ線たちを、足し算・畳み込み(min-plus)・定義域の制限つきで扱う。
/// 変化点は全部の関数で1つの splay 木の領域を共有する。関数は操作のたびに消費して作り直す。
#[derive(Default)]
pub struct SlopeTrickSuper {
    st: SplayTree<StsAct, false>,
}

impl SlopeTrickSuper {
    const INF: i64 = 1 << 60;

    pub fn new() -> Self {
        Self { st: SplayTree::new() }
    }

    fn node(x: i64, a: i64) -> (i64, i64, i64) {
        (a, x * a, x)
    }

    fn empty_func() -> SlopeFunc {
        SlopeFunc {
            root: None,
            x0: Self::INF,
            x1: -Self::INF,
            a0: 0,
            y0: 0,
        }
    }

    /// 変化点の数。
    pub fn len(&self, f: &SlopeFunc) -> usize {
        self.st.len(f.root)
    }

    /// [l, r] で y = a x + b。
    pub fn segment_func(&mut self, l: i64, r: i64, a: i64, b: i64) -> SlopeFunc {
        assert!(l <= r);
        SlopeFunc {
            root: None,
            x0: l,
            x1: r,
            a0: a,
            y0: a * l + b,
        }
    }

    /// 点列 (x, y)(x は昇順、隣どうしの傾きは整数で広義単調増加)を結ぶ折れ線。
    pub fn from_points(&mut self, point: &[(i64, i64)]) -> SlopeFunc {
        let n = point.len();
        assert!(n >= 1 && point.windows(2).all(|w| w[0].0 < w[1].0));
        if n == 1 {
            return self.segment_func(point[0].0, point[0].0, 0, point[0].1);
        }
        let slope = |i: usize| (point[i + 1].1 - point[i].1) / (point[i + 1].0 - point[i].0);
        let a0 = slope(0);
        let mut dat = Vec::with_capacity(n - 2);
        let mut a = a0;
        for i in 1..n - 1 {
            let a1 = slope(i);
            dat.push(Self::node(point[i].0, a1 - a));
            a = a1;
        }
        SlopeFunc {
            root: self.st.from_vec(&dat),
            x0: point[0].0,
            x1: point[n - 1].0,
            a0,
            y0: point[0].1,
        }
    }

    pub fn domain(&self, f: &SlopeFunc) -> (i64, i64) {
        (f.x0, f.x1)
    }

    pub fn eval(&mut self, f: &mut SlopeFunc, x: i64) -> i64 {
        assert!(f.x0 <= x && x <= f.x1);
        let (l, r) = self.st.split_max_right(f.root, |d| d.2 <= x);
        let (a_sum, xa_sum, _) = self.st.all_prod(l);
        f.root = self.st.merge(l, r);
        f.y0 + f.a0 * (x - f.x0) + a_sum * x - xa_sum
    }

    /// 定義域を [l, r] との共通部分にする。
    pub fn restrict_domain(&mut self, f: SlopeFunc, l: i64, r: i64) -> SlopeFunc {
        assert!(l <= r);
        let (l, r) = (l.max(f.x0), r.min(f.x1));
        if l > r {
            return Self::empty_func();
        }
        // 右側: r 以上の変化点を捨てる。左側: l 以下の変化点を a0, y0 にまとめる
        let (keep, _) = self.st.split_max_right(f.root, |d| d.2 < r);
        let (left, rest) = self.st.split_max_right(keep, |d| d.2 <= l);
        let (a_sum, xa_sum, _) = self.st.all_prod(left);
        SlopeFunc {
            root: rest,
            x0: l,
            x1: r,
            a0: f.a0 + a_sum,
            y0: f.y0 + f.a0 * (l - f.x0) + a_sum * l - xa_sum,
        }
    }

    // x の昇順に並んだ変化点 dat を、木 root に混ぜる
    fn insert_sorted(&mut self, root: Option<u32>, dat: &[(i64, i64, i64)]) -> Option<u32> {
        if root.is_none() {
            return self.st.from_vec(dat);
        }
        let (mut left, mut rest) = (None, root);
        for &d in dat {
            let (l, r) = self.st.split_max_right(rest, |e| e.2 < d.2);
            left = self.st.merge(left, l);
            let c = self.st.new_node(d);
            left = self.st.merge(left, Some(c));
            rest = r;
        }
        self.st.merge(left, rest)
    }

    /// f + g。定義域は同じであること。変化点の少ない方を多い方へ入れる。
    pub fn add(&mut self, mut f: SlopeFunc, mut g: SlopeFunc) -> SlopeFunc {
        assert!(f.x0 == g.x0 && f.x1 == g.x1);
        if self.len(&f) < self.len(&g) {
            std::mem::swap(&mut f, &mut g);
        }
        let tmp = self.st.get_all(g.root);
        SlopeFunc {
            root: self.insert_sorted(f.root, &tmp),
            x0: f.x0,
            x1: f.x1,
            a0: f.a0 + g.a0,
            y0: f.y0 + g.y0,
        }
    }

    /// 全部の和。定義域は全部同じであること。
    pub fn sum_all(&mut self, mut funcs: Vec<SlopeFunc>) -> SlopeFunc {
        assert!(!funcs.is_empty() && funcs.iter().all(|g| g.x0 == funcs[0].x0 && g.x1 == funcs[0].x1));
        let idx = (0..funcs.len()).max_by_key(|&i| self.len(&funcs[i])).unwrap();
        let mut f = funcs.swap_remove(idx);
        let mut dat = Vec::new();
        for g in funcs {
            f.y0 += g.y0;
            f.a0 += g.a0;
            dat.extend(self.st.get_all(g.root));
        }
        dat.sort_unstable_by_key(|d| d.2);
        f.root = self.insert_sorted(f.root, &dat);
        f
    }

    /// g(x) = f(x - add_x) + add_y。
    pub fn shift(&mut self, mut f: SlopeFunc, add_x: i64, add_y: i64) -> SlopeFunc {
        let n = self.st.len(f.root);
        self.st.apply(&mut f.root, 0, n, add_x);
        f.x0 += add_x;
        f.x1 += add_x;
        f.y0 += add_y;
        f
    }

    /// h(z) = min_{x + y = z} f(x) + g(y)。
    pub fn convolve(&mut self, mut f: SlopeFunc, mut g: SlopeFunc) -> SlopeFunc {
        if f.x0 > f.x1 || g.x0 > g.x1 {
            return Self::empty_func();
        }
        if self.len(&f) < self.len(&g) {
            std::mem::swap(&mut f, &mut g);
        }
        let (gx, gy) = (g.x0, g.y0);
        let mut f = self.shift(f, gx, gy);
        let g = self.shift(g, -gx, -gy);
        if self.len(&g) == 0 {
            return self.convolve_segment(f, 0, g.x1, g.a0, 0);
        }
        // g を線分に分けて、傾きの合う位置へ1本ずつ差し込む
        let tmp = self.st.get_all(g.root);
        f = self.convolve_segment(f, 0, tmp[0].2, g.a0, 0);
        let mut a = g.a0;
        for i in 0..tmp.len() {
            let nx = if i + 1 < tmp.len() { tmp[i + 1].2 } else { g.x1 };
            a += tmp[i].0;
            f = self.convolve_segment(f, 0, nx - tmp[i].2, a, 0);
        }
        f
    }

    /// f と「[x0, x1] で y = a x + b」の畳み込み。
    pub fn convolve_segment(&mut self, f: SlopeFunc, x0: i64, x1: i64, a: i64, b: i64) -> SlopeFunc {
        assert!(x0 <= x1);
        if f.x0 > f.x1 {
            return Self::empty_func();
        }
        let mut f = self.shift(f, x0, a * x0 + b);
        let d = x1 - x0;
        if d == 0 {
            return f;
        }
        if f.x0 == f.x1 {
            return SlopeFunc {
                root: None,
                x0: f.x0,
                x1: f.x0 + d,
                a0: a,
                y0: f.y0,
            };
        }
        let n = self.st.len(f.root);
        // 先頭に挿入できる場合
        if a <= f.a0 {
            self.st.apply(&mut f.root, 0, n, d);
            let c = self.st.new_node(Self::node(f.x0 + d, f.a0 - a));
            f.root = self.st.merge(Some(c), f.root);
            f.x1 += d;
            f.a0 = a;
            return f;
        }
        // 末尾に挿入できる場合
        let a_last = f.a0 + self.st.all_prod(f.root).0;
        if a_last <= a {
            let c = self.st.new_node(Self::node(f.x1, a - a_last));
            f.root = self.st.merge(f.root, Some(c));
            f.x1 += d;
            return f;
        }
        // 間のどこかに挿入
        let a0 = f.a0;
        let (l, mut r) = self.st.split_max_right_prod(f.root, |p| a0 + p.0 < a);
        let a1 = a - (self.st.all_prod(l).0 + a0);
        let (aa, _, xx) = self.st.get(&mut r, 0);
        let nr = self.st.len(r);
        self.st.apply(&mut r, 0, nr, d);
        self.st.set(&mut r, 0, Self::node(xx + d, aa - a1));
        let c = self.st.new_node(Self::node(xx, a1));
        f.root = self.st.merge3(l, Some(c), r);
        f.x1 += d;
        f
    }

    pub fn add_const(&mut self, mut f: SlopeFunc, a: i64) -> SlopeFunc {
        f.y0 += a;
        f
    }

    /// a x + b を足す。$O(1)$。
    pub fn add_linear(&mut self, mut f: SlopeFunc, a: i64, b: i64) -> SlopeFunc {
        f.y0 += a * f.x0 + b;
        f.a0 += a;
        f
    }

    /// (a - x)+ を足す。
    pub fn add_a_minus_x(&mut self, f: SlopeFunc, a: i64) -> SlopeFunc {
        let (x0, x1) = (f.x0, f.x1);
        if x0 > x1 || a <= x0 {
            return f;
        }
        if x1 <= a {
            return self.add_linear(f, -1, a);
        }
        let g = self.from_points(&[(x0, a - x0), (a, 0), (x1, 0)]);
        self.add(f, g)
    }

    /// (x - a)+ を足す。
    pub fn add_x_minus_a(&mut self, f: SlopeFunc, a: i64) -> SlopeFunc {
        let (x0, x1) = (f.x0, f.x1);
        if x0 > x1 || x1 <= a {
            return f;
        }
        if a <= x0 {
            return self.add_linear(f, 1, -a);
        }
        let g = self.from_points(&[(x0, 0), (a, 0), (x1, x1 - a)]);
        self.add(f, g)
    }

    /// |x - a| を足す。
    pub fn add_abs(&mut self, f: SlopeFunc, a: i64) -> SlopeFunc {
        let f = self.add_a_minus_x(f, a);
        self.add_x_minus_a(f, a)
    }

    /// (最小値, それを取る最小の x)。定義域が空なら `None`。
    pub fn get_min(&mut self, f: &mut SlopeFunc) -> Option<(i64, i64)> {
        if f.x0 > f.x1 {
            return None;
        }
        if f.a0 >= 0 {
            return Some((f.y0, f.x0));
        }
        let a0 = f.a0;
        let (l, mut r) = self.st.split_max_right_prod(f.root, |p| a0 + p.0 < 0);
        let (a_sum, xa_sum, _) = self.st.all_prod(l);
        let x = if r.is_some() { self.st.get(&mut r, 0).2 } else { f.x1 };
        f.root = self.st.merge(l, r);
        Some((f.y0 + f.a0 * (x - f.x0) + x * a_sum - xa_sum, x))
    }

    /// 最小点より右を平らにする(f(x) ← min_{y <= x} f(y))。
    pub fn clear_right(&mut self, mut f: SlopeFunc) -> SlopeFunc {
        if f.a0 >= 0 {
            f.root = None;
            f.a0 = 0;
            return f;
        }
        let a0 = f.a0;
        let (l, mut r) = self.st.split_max_right_prod(f.root, |p| a0 + p.0 < 0);
        f.root = l;
        if r.is_none() {
            return f;
        }
        let x = self.st.get(&mut r, 0).2;
        let c = self.st.new_node(Self::node(x, -(a0 + self.st.all_prod(l).0)));
        f.root = self.st.merge(l, Some(c));
        f
    }

    /// 最小点より左を平らにする(f(x) ← min_{y >= x} f(y))。
    pub fn clear_left(&mut self, mut f: SlopeFunc) -> SlopeFunc {
        if f.a0 >= 0 {
            return f;
        }
        let a0 = f.a0;
        let (l, mut r) = self.st.split_max_right_prod(f.root, |p| a0 + p.0 < 0);
        let (a_sum, xa_sum, _) = self.st.all_prod(l);
        if r.is_none() {
            // 定数にする
            let x = f.x1;
            f.y0 += a0 * (x - f.x0) + x * a_sum - xa_sum;
            f.root = None;
            f.a0 = 0;
            return f;
        }
        let (aa, _, x) = self.st.get(&mut r, 0);
        f.y0 += a0 * (x - f.x0) + x * a_sum - xa_sum;
        self.st.set(&mut r, 0, Self::node(x, a0 + a_sum + aa));
        f.root = r;
        f.a0 = 0;
        f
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

    // 全探索用: 整数の点 x0, x0+1, ... での値
    #[derive(Clone, Debug)]
    struct Brute {
        x0: i64,
        v: Vec<i64>,
    }

    impl Brute {
        fn x1(&self) -> i64 {
            self.x0 + self.v.len() as i64 - 1
        }
        fn map(&mut self, f: impl Fn(i64) -> i64) {
            for (i, y) in self.v.iter_mut().enumerate() {
                *y += f(self.x0 + i as i64);
            }
        }
        fn restrict(&mut self, l: i64, r: i64) {
            let (l, r) = (l.max(self.x0), r.min(self.x1()));
            self.v = self.v[(l - self.x0) as usize..=(r - self.x0) as usize].to_vec();
            self.x0 = l;
        }
        fn argmin(&self) -> (i64, i64, i64) {
            let m = *self.v.iter().min().unwrap();
            let first = self.v.iter().position(|&y| y == m).unwrap() as i64;
            let last = self.v.iter().rposition(|&y| y == m).unwrap() as i64;
            (m, self.x0 + first, self.x0 + last)
        }
    }

    #[test]
    fn slope_trick_1_brute() {
        for _ in 0..2000 {
            let mk = || {
                let l = rnd(-8, 8);
                let r = l + rnd(0, 8);
                let (a, b) = (rnd(-3, 4), rnd(-10, 11));
                (
                    SlopeTrick1::segment_func(l, r, a, b),
                    Brute {
                        x0: l,
                        v: (l..=r).map(|x| a * x + b).collect(),
                    },
                )
            };
            let (mut f, mut br) = mk();
            for _ in 0..15 {
                match rng(8) {
                    0 => {
                        let (a, b) = (rnd(-3, 4), rnd(-10, 11));
                        f.add_linear(a, b);
                        br.map(|x| a * x + b);
                    }
                    1 => {
                        let a = rnd(-12, 13);
                        f.add_a_minus_x(a);
                        br.map(|x| (a - x).max(0));
                    }
                    2 => {
                        let a = rnd(-12, 13);
                        f.add_x_minus_a(a);
                        br.map(|x| (x - a).max(0));
                    }
                    3 => {
                        let a = rnd(-12, 13);
                        f.add_abs(a);
                        br.map(|x| (x - a).abs());
                    }
                    4 => {
                        f.clear_inc();
                        for i in 1..br.v.len() {
                            br.v[i] = br.v[i].min(br.v[i - 1]);
                        }
                    }
                    5 => {
                        let (l, r) = (rnd(-12, 13), rnd(-12, 13));
                        if l.max(br.x0) <= r.min(br.x1()) {
                            f.restrict_domain(l, r);
                            br.restrict(l, r);
                        }
                    }
                    _ => {
                        // 別の関数を何手か育ててから足す
                        let (mut g, mut bg) = mk();
                        for _ in 0..rng(4) {
                            let a = rnd(-12, 13);
                            g.add_abs(a);
                            bg.map(|x| (x - a).abs());
                        }
                        let (l, r) = (br.x0.max(bg.x0), br.x1().min(bg.x1()));
                        if l <= r {
                            f.add(g);
                            br.restrict(l, r);
                            bg.restrict(l, r);
                            for i in 0..br.v.len() {
                                br.v[i] += bg.v[i];
                            }
                        }
                    }
                }
                assert_eq!(f.domain(), (br.x0, br.x1()));
                for x in br.x0..=br.x1() {
                    assert_eq!(f.eval(x), br.v[(x - br.x0) as usize] as i128);
                }
                let (m, l, r) = f.get_min();
                let (bm, bl, bright) = br.argmin();
                assert_eq!((m, l, r), (bm as i128, bl, bright));
            }
        }
    }

    // 傾きが整数の凸な折れ線を乱数で作る
    fn random_convex(st: &mut SlopeTrickSuper) -> (SlopeFunc, Brute) {
        let x0 = rnd(-6, 6);
        let n = 1 + rng(7) as usize;
        let mut slopes: Vec<i64> = (0..n - 1).map(|_| rnd(-4, 5)).collect();
        slopes.sort_unstable();
        let mut v = vec![rnd(-10, 11)];
        for s in &slopes {
            v.push(v.last().unwrap() + s);
        }
        // 折れ線の頂点は適当に間引く(同じ傾きが続く所は消してよい)
        let mut pts = vec![(x0, v[0])];
        for i in 1..n {
            if i == n - 1 || slopes[i - 1] != slopes[i] || rng(2) == 0 {
                pts.push((x0 + i as i64, v[i]));
            }
        }
        (st.from_points(&pts), Brute { x0, v })
    }

    #[test]
    fn slope_trick_super_brute() {
        for _ in 0..3000 {
            let mut st = SlopeTrickSuper::new();
            let (mut f, mut br) = random_convex(&mut st);
            for _ in 0..12 {
                match rng(12) {
                    0 => {
                        let (a, b) = (rnd(-3, 4), rnd(-10, 11));
                        f = st.add_linear(f, a, b);
                        br.map(|x| a * x + b);
                    }
                    1 => {
                        let a = rnd(-12, 13);
                        f = st.add_a_minus_x(f, a);
                        br.map(|x| (a - x).max(0));
                    }
                    2 => {
                        let a = rnd(-12, 13);
                        f = st.add_x_minus_a(f, a);
                        br.map(|x| (x - a).max(0));
                    }
                    3 => {
                        let a = rnd(-12, 13);
                        f = st.add_abs(f, a);
                        br.map(|x| (x - a).abs());
                    }
                    4 => {
                        f = st.clear_right(f);
                        for i in 1..br.v.len() {
                            br.v[i] = br.v[i].min(br.v[i - 1]);
                        }
                    }
                    5 => {
                        f = st.clear_left(f);
                        for i in (0..br.v.len() - 1).rev() {
                            br.v[i] = br.v[i].min(br.v[i + 1]);
                        }
                    }
                    6 => {
                        let (l, r) = (rnd(-12, 13), rnd(-12, 13));
                        if l <= r && l.max(br.x0) <= r.min(br.x1()) {
                            f = st.restrict_domain(f, l, r);
                            br.restrict(l, r);
                        }
                    }
                    7 => {
                        let (dx, dy) = (rnd(-3, 4), rnd(-5, 6));
                        f = st.shift(f, dx, dy);
                        br.x0 += dx;
                        br.map(|_| dy);
                    }
                    8 | 9 => {
                        // 畳み込み
                        let (g, bg) = if rng(2) == 0 {
                            random_convex(&mut st)
                        } else {
                            let (l, d, a, b) = (rnd(-4, 5), rnd(0, 5), rnd(-4, 5), rnd(-5, 6));
                            (
                                st.segment_func(l, l + d, a, b),
                                Brute {
                                    x0: l,
                                    v: (l..=l + d).map(|x| a * x + b).collect(),
                                },
                            )
                        };
                        let mut nv = vec![i64::MAX; br.v.len() + bg.v.len() - 1];
                        for (i, &p) in br.v.iter().enumerate() {
                            for (j, &q) in bg.v.iter().enumerate() {
                                nv[i + j] = nv[i + j].min(p + q);
                            }
                        }
                        f = if rng(2) == 0 {
                            st.convolve(f, g)
                        } else {
                            st.convolve(g, f)
                        };
                        br = Brute {
                            x0: br.x0 + bg.x0,
                            v: nv,
                        };
                        if br.v.len() > 40 {
                            let l = br.x0;
                            f = st.restrict_domain(f, l, l + 20);
                            br.restrict(l, l + 20);
                        }
                    }
                    _ => {
                        // 足し算。定義域をそろえてから
                        let k = 1 + rng(3) as usize;
                        let mut gs = Vec::new();
                        let (mut l, mut r) = (br.x0, br.x1());
                        for _ in 0..k {
                            let (g, bg) = random_convex(&mut st);
                            l = l.max(bg.x0);
                            r = r.min(bg.x1());
                            gs.push((g, bg));
                        }
                        if l > r {
                            continue;
                        }
                        f = st.restrict_domain(f, l, r);
                        br.restrict(l, r);
                        let mut funcs = Vec::new();
                        for (g, mut bg) in gs {
                            funcs.push(st.restrict_domain(g, l, r));
                            bg.restrict(l, r);
                            for i in 0..br.v.len() {
                                br.v[i] += bg.v[i];
                            }
                        }
                        if k == 1 {
                            let g = funcs.pop().unwrap();
                            f = if rng(2) == 0 { st.add(f, g) } else { st.add(g, f) };
                        } else {
                            funcs.push(f);
                            f = st.sum_all(funcs);
                        }
                    }
                }
                assert_eq!(st.domain(&f), (br.x0, br.x1()));
                for x in br.x0..=br.x1() {
                    assert_eq!(st.eval(&mut f, x), br.v[(x - br.x0) as usize]);
                }
                let (bm, bl, _) = br.argmin();
                assert_eq!(st.get_min(&mut f), Some((bm, bl)));
            }
        }
        let mut st = SlopeTrickSuper::new();
        let f = st.segment_func(0, 3, 1, 0);
        let mut e = st.restrict_domain(f, 5, 8);
        assert_eq!(st.get_min(&mut e), None);
    }
}
