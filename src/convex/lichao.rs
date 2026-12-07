//! 移植元: https://maspypy.github.io/library/convex/lichao.hpp
//!         https://maspypy.github.io/library/convex/dynamic_lichao.hpp

// region: LiChaoFunc
/// Li Chao 木に載せる関数。どの2つも高々1回しか上下が入れ替わらないこと(直線など)。
pub trait LiChaoFunc: Copy {
    type Value: PartialOrd + Copy;
    fn eval(&self, x: i64) -> Self::Value;
}

/// y = a x + b
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Line {
    pub a: i64,
    pub b: i64,
}

impl LiChaoFunc for Line {
    type Value = i64;
    #[inline]
    fn eval(&self, x: i64) -> i64 {
        self.a * x + self.b
    }
}
// endregion

// region: LiChaoTree requires=LiChaoFunc
/// 関数(直線・線分)の追加と、点 x での最小値(`MINIMIZE = false` なら最大値)。
/// `COMPRESS = true` は評価点を先に渡す版、`false` は整数区間 [lo, hi) の版。
pub struct LiChaoTree<F: LiChaoFunc, const COMPRESS: bool, const MINIMIZE: bool> {
    xs: Vec<i64>,
    lo: i64,
    hi: i64,
    dat: Vec<F>,
    n: usize,
    size: usize,
}

impl<F: LiChaoFunc, const MINIMIZE: bool> LiChaoTree<F, true, MINIMIZE> {
    /// 評価点の一覧と、何も足していないときの関数(最小化なら定数 ∞ など)。
    pub fn new_compress(pts: &[i64], default_fn: F) -> Self {
        let mut xs = pts.to_vec();
        xs.sort_unstable();
        xs.dedup();
        if xs.is_empty() {
            xs.push(0);
        }
        let n = xs.len();
        let size = n.next_power_of_two();
        Self {
            xs,
            lo: 0,
            hi: 0,
            dat: vec![default_fn; size << 1],
            n,
            size,
        }
    }
}

impl<F: LiChaoFunc, const MINIMIZE: bool> LiChaoTree<F, false, MINIMIZE> {
    /// 評価点が [lo, hi) の整数。
    pub fn new_range(lo: i64, hi: i64, default_fn: F) -> Self {
        let n = (hi - lo) as usize;
        let size = n.next_power_of_two();
        Self {
            xs: Vec::new(),
            lo,
            hi,
            dat: vec![default_fn; size << 1],
            n,
            size,
        }
    }
}

impl<F: LiChaoFunc, const COMPRESS: bool, const MINIMIZE: bool> LiChaoTree<F, COMPRESS, MINIMIZE> {
    #[inline]
    fn get_idx(&self, x: i64) -> usize {
        if COMPRESS {
            return self.xs.partition_point(|&v| v < x);
        }
        assert!(self.lo <= x && x <= self.hi);
        (x - self.lo) as usize
    }

    #[inline]
    fn eval_inner(&self, f: &F, i: usize) -> F::Value {
        if COMPRESS {
            f.eval(self.xs[i.min(self.n - 1)])
        } else {
            f.eval((i as i64 + self.lo).min(self.hi - 1))
        }
    }

    #[inline]
    fn better(a: F::Value, b: F::Value) -> bool {
        if MINIMIZE { a < b } else { b < a }
    }

    /// 全域に関数 f を足す。
    pub fn add_line(&mut self, f: F) {
        self.add_line_at(1, f);
    }

    /// x が [xl, xr) の範囲にだけ関数 f を足す。
    pub fn add_segment(&mut self, xl: i64, xr: i64, f: F) {
        let (mut l, mut r) = (self.get_idx(xl) + self.size, self.get_idx(xr) + self.size);
        while l < r {
            if l & 1 == 1 {
                self.add_line_at(l, f);
                l += 1;
            }
            if r & 1 == 1 {
                r -= 1;
                self.add_line_at(r, f);
            }
            l >>= 1;
            r >>= 1;
        }
    }

    /// 点 x での最適値と、それを与える関数。
    pub fn query(&self, x: i64) -> (F::Value, F) {
        let mut f = self.dat[0];
        let mut fx = f.eval(x);
        let mut i = self.get_idx(x) + self.size;
        while i > 0 {
            let g = self.dat[i];
            let gx = g.eval(x);
            if Self::better(gx, fx) {
                f = g;
                fx = gx;
            }
            i >>= 1;
        }
        (fx, f)
    }

    /// 点 x での最適値だけ。どの関数が与えたかが要らないときの軽い版(`query(x).0` と同じ)。$O(\log N)$。
    pub fn query_value(&self, x: i64) -> F::Value {
        let mut fx = self.dat[0].eval(x);
        let mut i = self.get_idx(x) + self.size;
        while i > 0 {
            let gx = self.dat[i].eval(x);
            if Self::better(gx, fx) {
                fx = gx;
            }
            i >>= 1;
        }
        fx
    }

    fn add_line_at(&mut self, mut i: usize, mut f: F) {
        // 節点 i が担当する葉の区間 [l, r)。深さ upper_bit の節点は幅 size >> upper_bit を持つ
        let upper_bit = i.ilog2();
        let mut l = (self.size >> upper_bit) * (i - (1 << upper_bit));
        let mut r = l + (self.size >> upper_bit);
        while l < r {
            let g = self.dat[i];
            let bl = Self::better(self.eval_inner(&f, l), self.eval_inner(&g, l));
            let br = Self::better(self.eval_inner(&f, r - 1), self.eval_inner(&g, r - 1));
            if bl && br {
                self.dat[i] = f;
                return;
            }
            if !bl && !br {
                return;
            }
            let m = (l + r) / 2;
            let bm = Self::better(self.eval_inner(&f, m), self.eval_inner(&g, m));
            if bm {
                self.dat[i] = f;
                f = g;
            }
            // bm のときは f と g が入れ替わっているので、進む向きも逆になる
            if bm != bl {
                i *= 2;
                r = m;
            } else {
                i = 2 * i + 1;
                l = m;
            }
        }
    }
}
// endregion

// region: DynamicLiChaoTree requires=LiChaoFunc
const LICHAO_NIL: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct LiChaoNode {
    fid: u32,
    l: u32,
    r: u32,
}

/// 評価点が [lo, hi) の整数で、区間が広い(10^18 など)ときの Li Chao 木。必要なノードだけ作る。
/// 根は `Option<usize>`(空なら `None`)。`PERSISTENT = true` なら更新前の根も使い続けられる。
pub struct DynamicLiChaoTree<F: LiChaoFunc, const PERSISTENT: bool, const MINIMIZE: bool> {
    pub funcs: Vec<F>,
    pool: Vec<LiChaoNode>,
    lo: i64,
    hi: i64,
}

impl<F: LiChaoFunc, const PERSISTENT: bool, const MINIMIZE: bool> DynamicLiChaoTree<F, PERSISTENT, MINIMIZE> {
    pub fn new(lo: i64, hi: i64) -> Self {
        Self {
            funcs: Vec::new(),
            pool: Vec::new(),
            lo,
            hi,
        }
    }

    pub fn reset(&mut self) {
        self.funcs.clear();
        self.pool.clear();
    }

    pub fn new_root(&self) -> Option<usize> {
        None
    }

    fn new_node(&mut self) -> u32 {
        self.pool.push(LiChaoNode {
            fid: LICHAO_NIL,
            l: LICHAO_NIL,
            r: LICHAO_NIL,
        });
        self.pool.len() as u32 - 1
    }

    fn copy_node(&mut self, c: u32) -> u32 {
        if !PERSISTENT {
            return c;
        }
        self.pool.push(self.pool[c as usize]);
        self.pool.len() as u32 - 1
    }

    #[inline]
    fn better(a: F::Value, b: F::Value) -> bool {
        if MINIMIZE { a < b } else { b < a }
    }

    /// fid の関数が gid の関数より点 x で良いか。gid が空なら常に良い。
    #[inline]
    fn better_at(&self, fid: u32, gid: u32, x: i64) -> bool {
        gid == LICHAO_NIL || Self::better(self.funcs[fid as usize].eval(x), self.funcs[gid as usize].eval(x))
    }

    /// 全域に関数 f を足し、新しい根を返す。f の番号は追加した順(0 始まり)。
    pub fn add_line(&mut self, root: Option<usize>, f: F) -> Option<usize> {
        let fid = self.funcs.len() as u32;
        self.funcs.push(f);
        let root = root.map_or_else(|| self.new_node(), |r| r as u32);
        let (lo, hi) = (self.lo, self.hi);
        Some(self.add_line_rec(root, fid, lo, hi) as usize)
    }

    /// x が [xl, xr) の範囲にだけ関数 f を足し、新しい根を返す。
    pub fn add_segment(&mut self, root: Option<usize>, xl: i64, xr: i64, f: F) -> Option<usize> {
        let fid = self.funcs.len() as u32;
        self.funcs.push(f);
        let root = root.map_or_else(|| self.new_node(), |r| r as u32);
        let (lo, hi) = (self.lo, self.hi);
        Some(self.add_segment_rec(root, xl, xr, fid, lo, hi) as usize)
    }

    /// 点 x での (最適値, 関数の番号)。x を覆う関数がなければ `None`。
    pub fn query(&self, root: Option<usize>, x: i64) -> Option<(F::Value, usize)> {
        assert!(self.lo <= x && x < self.hi);
        let (mut c, mut l, mut r) = (root?, self.lo, self.hi);
        let mut res: Option<(F::Value, u32)> = None;
        loop {
            let node = self.pool[c];
            if node.fid != LICHAO_NIL {
                let v = self.funcs[node.fid as usize].eval(x);
                let take = match res {
                    None => true,
                    // 値が同じなら、最小化では番号の小さい方、最大化では大きい方(元の pair 比較と同じ)
                    Some((bv, bi)) => Self::better(v, bv) || (!Self::better(bv, v) && ((node.fid < bi) == MINIMIZE)),
                };
                if take {
                    res = Some((v, node.fid));
                }
            }
            let m = (l + r) / 2;
            let nxt = if x < m {
                r = m;
                node.l
            } else {
                l = m;
                node.r
            };
            if nxt == LICHAO_NIL {
                break;
            }
            c = nxt as usize;
        }
        res.map(|(v, i)| (v, i as usize))
    }

    fn add_segment_rec(&mut self, c: u32, xl: i64, xr: i64, fid: u32, node_l: i64, node_r: i64) -> u32 {
        let (xl, xr) = (xl.max(node_l), xr.min(node_r));
        if xl >= xr {
            return c;
        }
        if node_l < xl || xr < node_r {
            let c = self.copy_node(c);
            let node_m = (node_l + node_r) / 2;
            if self.pool[c as usize].l == LICHAO_NIL {
                self.pool[c as usize].l = self.new_node();
            }
            if self.pool[c as usize].r == LICHAO_NIL {
                self.pool[c as usize].r = self.new_node();
            }
            let l = self.add_segment_rec(self.pool[c as usize].l, xl, xr, fid, node_l, node_m);
            self.pool[c as usize].l = l;
            let r = self.add_segment_rec(self.pool[c as usize].r, xl, xr, fid, node_m, node_r);
            self.pool[c as usize].r = r;
            return c;
        }
        self.add_line_rec(c, fid, node_l, node_r)
    }

    fn add_line_rec(&mut self, c: u32, fid: u32, node_l: i64, node_r: i64) -> u32 {
        let gid = self.pool[c as usize].fid;
        let bl = self.better_at(fid, gid, node_l);
        let br = self.better_at(fid, gid, node_r - 1);
        if bl && br {
            let c = self.copy_node(c);
            self.pool[c as usize].fid = fid;
            return c;
        }
        if !bl && !br {
            return c;
        }
        let c = self.copy_node(c);
        let node_m = (node_l + node_r) / 2;
        let bm = self.better_at(fid, gid, node_m);
        // このノードに残らなかった方を、それが勝つ側の子へ下ろす
        let down = if bm {
            self.pool[c as usize].fid = fid;
            gid
        } else {
            fid
        };
        if bm == bl {
            if self.pool[c as usize].r == LICHAO_NIL {
                self.pool[c as usize].r = self.new_node();
            }
            let r = self.add_line_rec(self.pool[c as usize].r, down, node_m, node_r);
            self.pool[c as usize].r = r;
        } else {
            if self.pool[c as usize].l == LICHAO_NIL {
                self.pool[c as usize].l = self.new_node();
            }
            let l = self.add_line_rec(self.pool[c as usize].l, down, node_l, node_m);
            self.pool[c as usize].l = l;
        }
        c
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    const INF: i64 = 1 << 60;

    fn rnd(lo: i64, hi: i64) -> i64 {
        lo + rng((hi - lo) as u64) as i64
    }

    fn run_static<const COMPRESS: bool, const MINIMIZE: bool>(
        mut t: LiChaoTree<Line, COMPRESS, MINIMIZE>,
        pts: &[i64],
        default: i64,
    ) {
        let mut naive = vec![default; pts.len()];
        let upd = |a: &mut i64, v: i64| *a = if MINIMIZE { (*a).min(v) } else { (*a).max(v) };
        for _ in 0..200 {
            let f = Line {
                a: rnd(-20, 21),
                b: rnd(-100, 101),
            };
            if rng(2) == 0 {
                t.add_line(f);
                for (i, &x) in pts.iter().enumerate() {
                    upd(&mut naive[i], f.eval(x));
                }
            } else {
                let (mut i, mut j) = (rng(pts.len() as u64 + 1) as usize, rng(pts.len() as u64 + 1) as usize);
                if i > j {
                    std::mem::swap(&mut i, &mut j);
                }
                // 圧縮なしの版は右端に hi を渡せる
                let xr = if j == pts.len() { pts[j - 1] + 1 } else { pts[j] };
                let xl = if i == pts.len() { xr } else { pts[i] };
                t.add_segment(xl, xr, f);
                for k in i..j {
                    upd(&mut naive[k], f.eval(pts[k]));
                }
            }
            let k = rng(pts.len() as u64) as usize;
            let (v, g) = t.query(pts[k]);
            assert_eq!(v, naive[k]);
            assert_eq!(g.eval(pts[k]), v);
            assert_eq!(t.query_value(pts[k]), v);
        }
    }

    #[test]
    fn static_naive() {
        for _ in 0..50 {
            let n = 1 + rng(40) as usize;
            let mut pts: Vec<i64> = (0..n).map(|_| rnd(-1000, 1000)).collect();
            pts.sort_unstable();
            pts.dedup();
            run_static(
                LiChaoTree::<Line, true, true>::new_compress(&pts, Line { a: 0, b: INF }),
                &pts,
                INF,
            );
            run_static(
                LiChaoTree::<Line, true, false>::new_compress(&pts, Line { a: 0, b: -INF }),
                &pts,
                -INF,
            );
            let lo = rnd(-50, 50);
            let pts: Vec<i64> = (lo..lo + n as i64).collect();
            run_static(
                LiChaoTree::<Line, false, true>::new_range(lo, lo + n as i64, Line { a: 0, b: INF }),
                &pts,
                INF,
            );
            run_static(
                LiChaoTree::<Line, false, false>::new_range(lo, lo + n as i64, Line { a: 0, b: -INF }),
                &pts,
                -INF,
            );
        }
    }

    fn run_dynamic<const PERSISTENT: bool, const MINIMIZE: bool>() {
        for _ in 0..50 {
            let lo = rnd(-60, 10);
            let hi = lo + 1 + rng(60) as i64;
            let w = (hi - lo) as usize;
            let mut t = DynamicLiChaoTree::<Line, PERSISTENT, MINIMIZE>::new(lo, hi);
            let mut roots = vec![t.new_root()];
            let mut naive: Vec<Vec<Option<i64>>> = vec![vec![None; w]];
            for _ in 0..80 {
                let base = if PERSISTENT {
                    rng(roots.len() as u64) as usize
                } else {
                    roots.len() - 1
                };
                let mut cur = naive[base].clone();
                let f = Line {
                    a: rnd(-20, 21),
                    b: rnd(-100, 101),
                };
                let (xl, xr) = if rng(2) == 0 {
                    (lo, hi)
                } else {
                    (rnd(lo - 5, hi + 5), rnd(lo - 5, hi + 5))
                };
                let root = if (xl, xr) == (lo, hi) && rng(2) == 0 {
                    t.add_line(roots[base], f)
                } else {
                    t.add_segment(roots[base], xl, xr, f)
                };
                for x in xl.max(lo)..xr.min(hi) {
                    let v = f.eval(x);
                    let e = &mut cur[(x - lo) as usize];
                    *e = Some(match *e {
                        None => v,
                        Some(o) => {
                            if MINIMIZE {
                                o.min(v)
                            } else {
                                o.max(v)
                            }
                        }
                    });
                }
                roots.push(root);
                naive.push(cur);
                let from = if PERSISTENT { 0 } else { roots.len() - 1 };
                for k in from..roots.len() {
                    let x = rnd(lo, hi);
                    let got = t.query(roots[k], x);
                    assert_eq!(got.map(|g| g.0), naive[k][(x - lo) as usize]);
                    if let Some((v, id)) = got {
                        assert_eq!(t.funcs[id].eval(x), v);
                    }
                }
            }
        }
    }

    #[test]
    fn dynamic_naive() {
        run_dynamic::<false, true>();
        run_dynamic::<false, false>();
        run_dynamic::<true, true>();
        run_dynamic::<true, false>();
    }
}
