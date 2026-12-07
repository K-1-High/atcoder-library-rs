//! 移植元: https://maspypy.github.io/library/ds/piecewise_constant/piecewise_constant.hpp
//! ほか piecewise_constant_basic.hpp, piecewise_constant_acted.hpp, piecewise_constant_acted_RMQ.hpp

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::marker::PhantomData;

// region: PiecewiseConstant
/// 区分定数関数の値への作用。作用しないなら `PcNoAct<Y>` を使う。
/// `min_max` を使うなら、作用は大小を保つこと(加算など)。
pub trait PcAct {
    type Y: Copy + PartialOrd;
    type A: Clone;
    fn act(y: &Self::Y, a: &Self::A) -> Self::Y;
    /// 先に `older`、あとから `newer` をかける作用。
    fn compose(older: &Self::A, newer: &Self::A) -> Self::A;
}

/// 作用なし。
pub struct PcNoAct<Y>(PhantomData<fn() -> Y>);
impl<Y: Copy + PartialOrd> PcAct for PcNoAct<Y> {
    type Y = Y;
    type A = ();
    fn act(y: &Y, _: &()) -> Y {
        *y
    }
    fn compose(_: &(), _: &()) {}
}

struct PcNode<P: PcAct> {
    p: u32,
    l: u32,
    r: u32,
    size: u32,
    /// 区間 [x1, x2)。実際の座標は、境界の種類ごとのずれ add[c1], add[c2] を足したもの
    x1: i64,
    x2: i64,
    y: P::Y,
    y_min: P::Y,
    y_max: P::Y,
    c1: u8,
    c2: u8,
    lazy: Option<P::A>,
}

const PC_INC: u8 = 0;
const PC_DEC: u8 = 1;
const PC_L: u8 = 2;
const PC_R: u8 = 3;

/// 整数の上の区分定数関数 f。窓の min / max への置き換え(slide)がならし O(log N) でできる。
/// - `slide_min(a, b)`: f(x) を min(f(t) : x + a <= t <= x + b) に置き換える。`slide_max` も同じ
/// - `shift(a)`: f(x) を f(x - a) に置き換える
/// - `apply(l, r, a)`: [l, r) の値に作用させる。`get(x)`、`min_max(l, r)`
///
/// 区間を splay 木で持ち、境界を「値が上がる」「下がる」に分けて、種類ごとのずれをまとめて動かす。
/// slide で消える区間(両側より高い山・低い谷)は、長さの優先度つきキューから取り出す。
/// 定義域の端は ±(1 << 60) にすると無限とみなす。
pub struct PiecewiseConstant<P: PcAct> {
    n: Vec<PcNode<P>>,
    root: u32,
    /// (長さ, ノード)。que[0] は山(左が上がり・右が下がり)、que[1] は谷
    que: [BinaryHeap<Reverse<(i64, u32)>>; 2],
    add: [i64; 4],
    domain: [i64; 2],
    buf: Vec<u32>,
}

impl<P: PcAct> PiecewiseConstant<P> {
    pub const INF: i64 = 1 << 60;

    /// `pieces[i]` = (x1, x2, y): [x1, x2) で値 y。左から順に、すき間なく並んでいること。
    pub fn new(pieces: &[(i64, i64, P::Y)]) -> Self {
        assert!(!pieces.is_empty());
        let mut dat: Vec<(i64, i64, P::Y, u8, u8)> = vec![];
        for &(x1, x2, y) in pieces {
            assert!(x1 < x2);
            match dat.last_mut() {
                None => dat.push((x1, x2, y, PC_L, PC_R)),
                Some(last) => {
                    assert!(last.1 == x1);
                    if last.2 == y {
                        last.1 = x2;
                    } else {
                        let c = if last.2 < y { PC_INC } else { PC_DEC };
                        last.4 = c;
                        dat.push((x1, x2, y, c, PC_R));
                    }
                }
            }
        }
        let y0 = dat[0].2;
        let mut s = PiecewiseConstant {
            // 0 番は「ノードなし」
            n: vec![PcNode {
                p: 0,
                l: 0,
                r: 0,
                size: 0,
                x1: 0,
                x2: 0,
                y: y0,
                y_min: y0,
                y_max: y0,
                c1: 0,
                c2: 0,
                lazy: None,
            }],
            root: 0,
            que: [BinaryHeap::new(), BinaryHeap::new()],
            add: [0; 4],
            domain: [dat[0].0, dat.last().unwrap().1],
            buf: vec![],
        };
        for &(x1, x2, y, c1, c2) in &dat {
            let c = s.new_node(x1, x2, y, c1, c2);
            s.add_que(c);
            s.root = s.merge(s.root, c);
        }
        s
    }

    /// 区間の個数。
    pub fn len(&self) -> usize {
        self.n[self.root as usize].size as usize
    }

    pub fn is_empty(&self) -> bool {
        self.root == 0
    }

    /// 定義域 [l, r)。
    pub fn domain(&self) -> (i64, i64) {
        (self.domain[0], self.domain[1])
    }

    /// f(x) を f(x - a) に置き換える(グラフを右へ a ずらす)。
    pub fn shift(&mut self, a: i64) {
        for v in &mut self.add {
            *v += a;
        }
        if self.domain[0] != -Self::INF {
            self.domain[0] += a;
        }
        if self.domain[1] != Self::INF {
            self.domain[1] += a;
        }
    }

    /// f(x) を min(f(t) : x + a <= t <= x + b) に置き換える。定義域は [l - a, r - b) になる。
    pub fn slide_min(&mut self, a: i64, b: i64) {
        assert!(a <= b);
        self.slide(PC_INC, PC_DEC, a, b, 0);
    }

    /// f(x) を max(f(t) : x + a <= t <= x + b) に置き換える。定義域は [l - a, r - b) になる。
    pub fn slide_max(&mut self, a: i64, b: i64) {
        assert!(a <= b);
        self.slide(PC_DEC, PC_INC, a, b, 1);
    }

    /// 区間の一覧 (x1, x2, y)。
    pub fn get_all(&mut self) -> Vec<(i64, i64, P::Y)> {
        let mut res = Vec::with_capacity(self.len());
        let mut st: Vec<(u32, bool)> = vec![(self.root, false)];
        while let Some((c, visited)) = st.pop() {
            if c == 0 {
                continue;
            }
            if visited {
                let (x1, x2) = self.position(c);
                res.push((x1, x2, self.n[c as usize].y));
            } else {
                self.push(c);
                let (l, r) = (self.n[c as usize].l, self.n[c as usize].r);
                st.push((r, false));
                st.push((c, true));
                st.push((l, false));
            }
        }
        res
    }

    /// 定義域の左端を x まで広げ、広げた部分の値を y にする。
    pub fn extend_domain_left(&mut self, x: i64, y: P::Y) {
        if x == self.domain[0] {
            return;
        }
        assert!(x < self.domain[0]);
        self.root = self.splay_kth(self.root, 0);
        let r = self.root as usize;
        let color = if y < self.n[r].y { PC_INC } else { PC_DEC };
        let c = self.new_node(
            x - self.add[PC_L as usize],
            self.domain[0] - self.add[color as usize],
            y,
            PC_L,
            color,
        );
        self.n[r].c1 = color;
        self.n[r].x1 = self.domain[0] - self.add[color as usize];
        self.add_que(self.root);
        self.root = self.merge(c, self.root);
        self.domain[0] = x;
    }

    /// [l, r) の値に a を作用させる。
    pub fn apply(&mut self, l: i64, r: i64, a: &P::A) {
        if l == r {
            return;
        }
        let (x, y, z) = self.cut(l, r);
        self.apply_node(y, a);
        self.join(x, y, z, l, r);
    }

    /// [l, r) での値の (min, max)。空なら `None`。作用が大小を保つときだけ正しい。
    pub fn min_max(&mut self, l: i64, r: i64) -> Option<(P::Y, P::Y)> {
        if l == r {
            return None;
        }
        let (x, y, z) = self.cut(l, r);
        let res = (self.n[y as usize].y_min, self.n[y as usize].y_max);
        self.join(x, y, z, l, r);
        Some(res)
    }

    pub fn get(&mut self, x: i64) -> P::Y {
        assert!(self.domain[0] <= x && x < self.domain[1]);
        self.root = self.find_last(self.root, x);
        self.n[self.root as usize].y
    }

    // ---- 区間の切り貼り ----

    fn cut(&mut self, l: i64, r: i64) -> (u32, u32, u32) {
        assert!(self.domain[0] <= l && l < r && r <= self.domain[1]);
        let (a, tmp) = self.split_at(self.root, l, self.domain[0], self.domain[1]);
        let (b, c) = self.split_at(tmp, r, l, self.domain[1]);
        (a, b, c)
    }

    /// cut で切った 3 つをつなぎ直す。切り口の境界の種類を値の大小から決め直す。
    fn join(&mut self, mut a: u32, mut b: u32, mut c: u32, l: i64, r: i64) {
        if a != 0 {
            a = self.splay_kth(a, self.n[a as usize].size as usize - 1);
            b = self.splay_kth(b, 0);
            let color = if self.n[a as usize].y < self.n[b as usize].y {
                PC_INC
            } else {
                PC_DEC
            };
            let x = l - self.add[color as usize];
            (self.n[a as usize].c2, self.n[a as usize].x2) = (color, x);
            (self.n[b as usize].c1, self.n[b as usize].x1) = (color, x);
            self.add_que(a);
            self.add_que(b);
        } else {
            b = self.splay_kth(b, 0);
            (self.n[b as usize].c1, self.n[b as usize].x1) = (PC_L, l - self.add[PC_L as usize]);
        }
        if c != 0 {
            b = self.splay_kth(b, self.n[b as usize].size as usize - 1);
            c = self.splay_kth(c, 0);
            let color = if self.n[b as usize].y < self.n[c as usize].y {
                PC_INC
            } else {
                PC_DEC
            };
            let x = r - self.add[color as usize];
            (self.n[b as usize].c2, self.n[b as usize].x2) = (color, x);
            (self.n[c as usize].c1, self.n[c as usize].x1) = (color, x);
            self.add_que(b);
            self.add_que(c);
        } else {
            b = self.splay_kth(b, self.n[b as usize].size as usize - 1);
            (self.n[b as usize].c2, self.n[b as usize].x2) = (PC_R, r - self.add[PC_R as usize]);
        }
        let ab = self.merge(a, b);
        self.root = self.merge(ab, c);
    }

    /// 定義域が [a, b) の木 c を、座標 x で左右に分ける。
    fn split_at(&mut self, c: u32, x: i64, a: i64, b: i64) -> (u32, u32) {
        assert!(a <= x && x <= b);
        if a == x {
            return (0, c);
        }
        if b == x {
            return (c, 0);
        }
        let c = self.find_last(c, x);
        let (x1, _) = self.position(c);
        let ci = c as usize;
        if x1 == x {
            let l = self.n[ci].l;
            self.n[l as usize].p = 0;
            self.n[ci].l = 0;
            self.update(c);
            return (l, c);
        }
        let cr = self.new_node(
            x - self.add[PC_L as usize],
            self.n[ci].x2,
            self.n[ci].y,
            PC_L,
            self.n[ci].c2,
        );
        self.n[ci].c2 = PC_R;
        self.n[ci].x2 = x - self.add[PC_R as usize];
        let r = self.n[ci].r;
        if r != 0 {
            self.n[ci].r = 0;
            self.n[cr as usize].r = r;
            self.n[r as usize].p = cr;
        }
        self.update(c);
        self.update(cr);
        (c, cr)
    }

    fn position(&self, c: u32) -> (i64, i64) {
        let nd = &self.n[c as usize];
        let x1 = if nd.x1 <= -Self::INF {
            -Self::INF
        } else {
            nd.x1 + self.add[nd.c1 as usize]
        };
        let x2 = if nd.x2 >= Self::INF {
            Self::INF
        } else {
            nd.x2 + self.add[nd.c2 as usize]
        };
        (x1, x2)
    }

    fn slide(&mut self, stay: u8, mv: u8, a: i64, b: i64, qi: usize) {
        assert!(self.domain[0] < self.domain[1]);
        self.shift(-a);
        let b = b - a;
        if self.domain[1] != Self::INF {
            self.domain[1] -= b;
        }
        assert!(self.domain[0] < self.domain[1]);
        loop {
            while let Some(&Reverse((pri, c))) = self.que[qi].peek() {
                if pri + self.add[mv as usize] - self.add[stay as usize] > b {
                    break;
                }
                self.que[qi].pop();
                let ci = c as usize;
                let active = self.n[ci].p != 0 || c == self.root;
                if !active || self.n[ci].c1 != stay || self.n[ci].c2 != mv || self.n[ci].x2 - self.n[ci].x1 != pri {
                    continue;
                }
                // c は両側に呑まれて消える
                let (x1, x2) = self.position(c);
                self.splay(c);
                let (mut l, mut r) = (self.n[ci].l, self.n[ci].r);
                self.n[l as usize].p = 0;
                self.n[r as usize].p = 0;
                (self.n[ci].l, self.n[ci].r) = (0, 0);
                self.update(c);
                l = self.splay_kth(l, self.n[l as usize].size as usize - 1);
                r = self.splay_kth(r, 0);
                let color = if self.n[l as usize].y < self.n[r as usize].y {
                    PC_INC
                } else {
                    PC_DEC
                };
                if color == stay {
                    (self.n[r as usize].c1, self.n[r as usize].x1) = (stay, x1 - self.add[stay as usize]);
                    self.add_que(r);
                } else {
                    (self.n[l as usize].c2, self.n[l as usize].x2) = (mv, x2 - self.add[mv as usize]);
                    self.add_que(l);
                }
                self.root = self.merge(l, r);
            }
            // 左端の区間が消える
            self.root = self.splay_kth(self.root, 0);
            let (x1, x2) = self.position(self.root);
            if x2 - x1 <= b && self.n[self.root as usize].c2 == mv {
                let first = self.root;
                let mut rest = self.n[first as usize].r;
                self.n[rest as usize].p = 0;
                self.n[first as usize].r = 0;
                self.update(first);
                rest = self.splay_kth(rest, 0);
                (self.n[rest as usize].c1, self.n[rest as usize].x1) = (PC_L, x1 - self.add[PC_L as usize]);
                self.root = rest;
                continue;
            }
            // 右端の区間が消える
            self.root = self.splay_kth(self.root, self.n[self.root as usize].size as usize - 1);
            let (x1, x2) = self.position(self.root);
            if x2 - x1 <= b && self.n[self.root as usize].c1 == stay {
                let last = self.root;
                let mut rest = self.n[last as usize].l;
                self.n[rest as usize].p = 0;
                self.n[last as usize].l = 0;
                self.update(last);
                rest = self.splay_kth(rest, self.n[rest as usize].size as usize - 1);
                (self.n[rest as usize].c2, self.n[rest as usize].x2) = (PC_R, x2 - self.add[PC_R as usize]);
                self.root = rest;
                continue;
            }
            break;
        }
        self.add[mv as usize] -= b;
        self.add[PC_R as usize] -= b;
    }

    fn add_que(&mut self, c: u32) {
        let nd = &self.n[c as usize];
        let d = nd.x2 - nd.x1;
        if nd.c1 == PC_INC && nd.c2 == PC_DEC {
            self.que[0].push(Reverse((d, c)));
        }
        if nd.c1 == PC_DEC && nd.c2 == PC_INC {
            self.que[1].push(Reverse((d, c)));
        }
    }

    // ---- splay 木 ----

    fn new_node(&mut self, x1: i64, x2: i64, y: P::Y, c1: u8, c2: u8) -> u32 {
        self.n.push(PcNode {
            p: 0,
            l: 0,
            r: 0,
            size: 1,
            x1,
            x2,
            y,
            y_min: y,
            y_max: y,
            c1,
            c2,
            lazy: None,
        });
        self.n.len() as u32 - 1
    }

    fn apply_node(&mut self, c: u32, a: &P::A) {
        let nd = &mut self.n[c as usize];
        nd.y = P::act(&nd.y, a);
        nd.y_min = P::act(&nd.y_min, a);
        nd.y_max = P::act(&nd.y_max, a);
        nd.lazy = Some(match &nd.lazy {
            Some(g) => P::compose(g, a),
            None => a.clone(),
        });
    }

    fn push(&mut self, c: u32) {
        if let Some(a) = self.n[c as usize].lazy.take() {
            let (l, r) = (self.n[c as usize].l, self.n[c as usize].r);
            if l != 0 {
                self.apply_node(l, &a);
            }
            if r != 0 {
                self.apply_node(r, &a);
            }
        }
    }

    fn update(&mut self, c: u32) {
        let (l, r) = (self.n[c as usize].l as usize, self.n[c as usize].r as usize);
        let mut size = 1;
        let (mut lo, mut hi) = (self.n[c as usize].y, self.n[c as usize].y);
        for ch in [l, r] {
            if ch != 0 {
                size += self.n[ch].size;
                if self.n[ch].y_min < lo {
                    lo = self.n[ch].y_min;
                }
                if self.n[ch].y_max > hi {
                    hi = self.n[ch].y_max;
                }
            }
        }
        let nd = &mut self.n[c as usize];
        (nd.size, nd.y_min, nd.y_max) = (size, lo, hi);
    }

    fn rotate(&mut self, c: u32) {
        let p = self.n[c as usize].p;
        let g = self.n[p as usize].p;
        if self.n[p as usize].l == c {
            let b = self.n[c as usize].r;
            self.n[p as usize].l = b;
            if b != 0 {
                self.n[b as usize].p = p;
            }
            self.n[c as usize].r = p;
        } else {
            let b = self.n[c as usize].l;
            self.n[p as usize].r = b;
            if b != 0 {
                self.n[b as usize].p = p;
            }
            self.n[c as usize].l = p;
        }
        self.n[p as usize].p = c;
        self.n[c as usize].p = g;
        if g != 0 {
            if self.n[g as usize].l == p {
                self.n[g as usize].l = c;
            } else {
                self.n[g as usize].r = c;
            }
        }
        self.update(p);
        self.update(c);
    }

    /// 根から c までの遅延を下ろし済みとして、c を根にする。
    fn splay_pushed(&mut self, c: u32) {
        loop {
            let p = self.n[c as usize].p;
            if p == 0 {
                break;
            }
            let g = self.n[p as usize].p;
            if g != 0 {
                let same = (self.n[g as usize].l == p) == (self.n[p as usize].l == c);
                self.rotate(if same { p } else { c });
            }
            self.rotate(c);
        }
    }

    fn splay(&mut self, c: u32) {
        let mut buf = std::mem::take(&mut self.buf);
        buf.clear();
        let mut v = c;
        while v != 0 {
            buf.push(v);
            v = self.n[v as usize].p;
        }
        for &v in buf.iter().rev() {
            self.push(v);
        }
        self.buf = buf;
        self.splay_pushed(c);
    }

    fn splay_kth(&mut self, root: u32, mut k: usize) -> u32 {
        let mut c = root;
        loop {
            self.push(c);
            let ls = self.n[self.n[c as usize].l as usize].size as usize;
            if k < ls {
                c = self.n[c as usize].l;
            } else if k == ls {
                break;
            } else {
                k -= ls + 1;
                c = self.n[c as usize].r;
            }
        }
        self.splay_pushed(c);
        c
    }

    fn merge(&mut self, l: u32, r: u32) -> u32 {
        if l == 0 {
            return r;
        }
        if r == 0 {
            return l;
        }
        let l = self.splay_kth(l, self.n[l as usize].size as usize - 1);
        self.n[l as usize].r = r;
        self.n[r as usize].p = l;
        self.update(l);
        l
    }

    /// 左端の座標が x 以下である最後の区間を根にして返す。
    fn find_last(&mut self, root: u32, x: i64) -> u32 {
        let (mut c, mut best) = (root, 0);
        while c != 0 {
            self.push(c);
            let nd = &self.n[c as usize];
            if nd.x1 + self.add[nd.c1 as usize] <= x {
                best = c;
                c = nd.r;
            } else {
                c = nd.l;
            }
        }
        assert!(best != 0);
        self.splay_pushed(best);
        best
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    struct AddAct;
    impl PcAct for AddAct {
        type Y = i64;
        type A = i64;
        fn act(y: &i64, a: &i64) -> i64 {
            y + a
        }
        fn compose(f: &i64, g: &i64) -> i64 {
            f + g
        }
    }

    /// 素朴な表現: f[i] は座標 lo + i の値
    fn check<P: PcAct<Y = i64>>(pc: &mut PiecewiseConstant<P>, lo: i64, f: &[i64]) {
        assert_eq!(pc.domain(), (lo, lo + f.len() as i64));
        let all = pc.get_all();
        let mut flat = vec![];
        let mut x = lo;
        for &(x1, x2, y) in &all {
            assert!(x1 == x && x1 < x2);
            flat.extend(std::iter::repeat_n(y, (x2 - x1) as usize));
            x = x2;
        }
        assert_eq!(flat, f);
        assert_eq!(pc.len(), all.len());
        for _ in 0..3 {
            let i = rng(f.len() as u64) as usize;
            assert_eq!(pc.get(lo + i as i64), f[i]);
        }
    }

    fn run<P: PcAct<Y = i64, A = i64>>(with_act: bool) {
        for _ in 0..2000 {
            let n = 1 + rng(25) as usize;
            let mut lo = rng(20) as i64 - 10;
            let mut f: Vec<i64> = (0..n).map(|_| rng(5) as i64).collect();
            // 1 点ずつ・まとめて の両方の渡し方
            let pieces: Vec<(i64, i64, i64)> = if rng(2) == 0 {
                (0..n).map(|i| (lo + i as i64, lo + i as i64 + 1, f[i])).collect()
            } else {
                let mut p: Vec<(i64, i64, i64)> = vec![];
                for i in 0..n {
                    if i > 0 && rng(2) == 0 && p.last().unwrap().2 == f[i] {
                        p.last_mut().unwrap().1 += 1;
                    } else {
                        p.push((lo + i as i64, lo + i as i64 + 1, f[i]));
                    }
                }
                p
            };
            let mut pc = PiecewiseConstant::<P>::new(&pieces);
            check(&mut pc, lo, &f);
            for _ in 0..25 {
                let len = f.len() as i64;
                match rng(7) {
                    0 => {
                        let a = rng(9) as i64 - 4;
                        pc.shift(a);
                        lo += a;
                    }
                    1 | 2 => {
                        // 窓の幅 w = b - a は定義域が空にならない範囲で
                        let w = rng(len as u64) as i64;
                        let a = rng(7) as i64 - 3;
                        let is_min = rng(2) == 0;
                        if is_min {
                            pc.slide_min(a, a + w);
                        } else {
                            pc.slide_max(a, a + w);
                        }
                        let g: Vec<i64> = (0..(len - w) as usize)
                            .map(|i| {
                                let win = &f[i..=i + w as usize];
                                if is_min {
                                    *win.iter().min().unwrap()
                                } else {
                                    *win.iter().max().unwrap()
                                }
                            })
                            .collect();
                        f = g;
                        lo -= a;
                    }
                    3 => {
                        let k = rng(4) as usize;
                        let y = rng(5) as i64;
                        pc.extend_domain_left(lo - k as i64, y);
                        let mut g = vec![y; k];
                        g.extend(&f);
                        f = g;
                        lo -= k as i64;
                    }
                    4 | 5 if with_act => {
                        let (i, j) = (rng(len as u64 + 1) as usize, rng(len as u64 + 1) as usize);
                        let (l, r) = (i.min(j), i.max(j));
                        let a = rng(7) as i64 - 3;
                        pc.apply(lo + l as i64, lo + r as i64, &a);
                        f[l..r].iter_mut().for_each(|v| *v += a);
                    }
                    _ => {
                        let (i, j) = (rng(len as u64 + 1) as usize, rng(len as u64 + 1) as usize);
                        let (l, r) = (i.min(j), i.max(j));
                        let want = (l < r).then(|| (*f[l..r].iter().min().unwrap(), *f[l..r].iter().max().unwrap()));
                        assert_eq!(pc.min_max(lo + l as i64, lo + r as i64), want);
                    }
                }
                check(&mut pc, lo, &f);
            }
        }
    }

    #[test]
    fn matches_naive_with_action() {
        run::<AddAct>(true);
    }

    #[test]
    fn matches_naive_without_action() {
        struct Never;
        impl PcAct for Never {
            type Y = i64;
            type A = i64;
            fn act(_: &i64, _: &i64) -> i64 {
                unreachable!()
            }
            fn compose(_: &i64, _: &i64) -> i64 {
                unreachable!()
            }
        }
        run::<Never>(false);
    }

    #[test]
    fn infinite_domain() {
        let inf = PiecewiseConstant::<PcNoAct<i64>>::INF;
        let mut pc = PiecewiseConstant::<PcNoAct<i64>>::new(&[(-inf, 0, 5), (0, 3, 1), (3, 10, 7), (10, inf, 2)]);
        pc.slide_min(-2, 2);
        // [0, 3) の谷は左右に 2 ずつ広がり、[3, 10) の山は両側から 2 ずつ削れる
        assert_eq!(pc.get_all(), [(-inf, -2, 5), (-2, 5, 1), (5, 8, 7), (8, inf, 2)]);
        pc.slide_max(-1, 1);
        assert_eq!(pc.get_all(), [(-inf, -1, 5), (-1, 4, 1), (4, 9, 7), (9, inf, 2)]);
        pc.shift(100);
        assert_eq!((pc.get(98), pc.get(99), pc.get(108), pc.get(109)), (5, 1, 7, 2));
        pc.slide_min(-10, 10);
        // 値 1 は [99, 104) にあるので、窓 [x - 10, x + 10] がそこに触れる x は [89, 114)
        assert_eq!(pc.get_all(), [(-inf, 89, 5), (89, 114, 1), (114, inf, 2)]);
    }
}
