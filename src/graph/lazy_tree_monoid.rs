//! 移植元: https://maspypy.github.io/library/graph/ds/lazy_tree_monoid.hpp

use crate::alg::monoid::Reverse;
use crate::graph::tree::Tree;
use ac_library::{LazySegtree, MapMonoid, Monoid};
use std::convert::Infallible;
use std::marker::PhantomData;
use std::ops::{Add, Sub};

// region: LazyTreeMonoid requires=Tree,Reverse
/// `MM` の値側のモノイドだけを `Reverse` にした `MapMonoid`。作用はそのまま。
pub struct RevMap<MM>(Infallible, PhantomData<MM>);

impl<MM: MapMonoid> MapMonoid for RevMap<MM> {
    type M = Reverse<MM::M>;
    type F = MM::F;
    fn identity_map() -> Self::F {
        MM::identity_map()
    }
    fn mapping(f: &Self::F, x: &<MM::M as Monoid>::S) -> <MM::M as Monoid>::S {
        MM::mapping(f, x)
    }
    fn composition(f: &Self::F, g: &Self::F) -> Self::F {
        MM::composition(f, g)
    }
}

type S<MM> = <<MM as MapMonoid>::M as Monoid>::S;

/// `TreeMonoid` の遅延セグ木版。パス・部分木・部分木の外への一括作用
/// (`apply_path` / `apply_subtree` / `apply_outtree`)と、パス・部分木の積を O(log^2 n) で行う。
/// 作用が区間の長さに依存するなら(区間加算で和を持つ等)、ACL の流儀どおり値側に長さを持たせる。
/// 上り区間の積のため `RevMap<MM>` のセグ木も常に持つ。
pub struct LazyTreeMonoid<'a, T, MM: MapMonoid, const EDGE: bool> {
    tree: &'a Tree<T>,
    seg: LazySegtree<MM>,
    seg_r: LazySegtree<RevMap<MM>>,
}

impl<'a, T, MM, const EDGE: bool> LazyTreeMonoid<'a, T, MM, EDGE>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
    MM: MapMonoid,
{
    /// `f(i)` は頂点 i(`EDGE` なら辺 id i)の初期値。
    pub fn new(tree: &'a Tree<T>, f: impl Fn(usize) -> S<MM>) -> Self {
        let dat: Vec<S<MM>> = (0..tree.n)
            .map(|k| {
                let v = tree.order[k];
                if !EDGE {
                    f(v)
                } else {
                    tree.v_to_e[v].map_or_else(MM::M::identity, &f)
                }
            })
            .collect();
        LazyTreeMonoid {
            tree,
            seg: LazySegtree::from(dat.clone()),
            seg_r: LazySegtree::from(dat),
        }
    }

    fn pos(&self, i: usize) -> usize {
        self.tree.lid[if EDGE { self.tree.e_to_v[i] } else { i }]
    }

    pub fn set(&mut self, i: usize, x: S<MM>) {
        let p = self.pos(i);
        self.seg.set(p, x.clone());
        self.seg_r.set(p, x);
    }

    pub fn get(&mut self, i: usize) -> S<MM> {
        let p = self.pos(i);
        self.seg.get(p)
    }

    /// 全頂点(`EDGE` なら全辺)の値。
    pub fn get_all(&mut self) -> Vec<S<MM>> {
        (0..self.tree.n - EDGE as usize).map(|i| self.get(i)).collect()
    }

    fn get_prod(&mut self, a: usize, b: usize) -> S<MM> {
        if a <= b {
            self.seg.prod(a..=b)
        } else {
            self.seg_r.prod(b..=a)
        }
    }

    pub fn prod_path(&mut self, u: usize, v: usize) -> S<MM> {
        let mut val = MM::M::identity();
        for (a, b) in self.tree.path_decomposition(u, v, EDGE) {
            val = MM::M::binary_operation(&val, &self.get_prod(a, b));
        }
        val
    }

    /// u の部分木の積(lid 順)。`root` で根の付け替え(`EDGE` では未対応)。
    pub fn prod_subtree(&mut self, u: usize, root: Option<usize>) -> S<MM> {
        let t = self.tree;
        match root {
            Some(r) if r == u => self.seg.all_prod(),
            Some(r) if t.in_subtree(r, u) => {
                assert!(!EDGE, "辺に値を載せた場合の根の付け替えは未対応(C++ も同じ)");
                let c = t.jump(u, r, 1).unwrap();
                let l = self.seg.prod(..t.lid[c]);
                MM::M::binary_operation(&l, &self.seg.prod(t.rid[c]..))
            }
            _ => self.seg.prod(t.lid[u] + EDGE as usize..t.rid[u]),
        }
    }

    pub fn apply_path(&mut self, u: usize, v: usize, f: MM::F) {
        for (a, b) in self.tree.path_decomposition(u, v, EDGE) {
            let (l, r) = (a.min(b), a.max(b));
            self.seg.apply_range(l..=r, f.clone());
            self.seg_r.apply_range(l..=r, f.clone());
        }
    }

    /// u の部分木に作用(`EDGE` なら u と親の辺は含まない)。
    pub fn apply_subtree(&mut self, u: usize, f: MM::F) {
        let (l, r) = (self.tree.lid[u] + EDGE as usize, self.tree.rid[u]);
        self.seg.apply_range(l..r, f.clone());
        self.seg_r.apply_range(l..r, f);
    }

    /// u の部分木の外に作用(`EDGE` なら u と親の辺は外側に入る)。
    pub fn apply_outtree(&mut self, u: usize, f: MM::F) {
        let e = EDGE as usize;
        let (l, r, n) = (self.tree.lid[u], self.tree.rid[u], self.tree.n);
        for range in [e..l + e, r..n] {
            self.seg.apply_range(range.clone(), f.clone());
            self.seg_r.apply_range(range, f.clone());
        }
    }

    /// u→v のパス上で `check(prod_path(u, x))` が true の最後の頂点 x(`TreeMonoid::max_path` と同じ)。
    pub fn max_path(&mut self, check: impl Fn(&S<MM>) -> bool, u: usize, v: usize) -> Option<usize> {
        let t = self.tree;
        // (a, b, 上りか)。長さ 1 の区間は a == b で向きが決まらないので、向きを別に持つ
        let segs: Vec<(usize, usize, bool)> = if EDGE {
            if !check(&MM::M::identity()) {
                return None;
            }
            let lca = t.lca(u, v);
            let up = t
                .path_decomposition(u, lca, true)
                .into_iter()
                .map(|(a, b)| (a, b, true));
            let down = t
                .path_decomposition(lca, v, true)
                .into_iter()
                .map(|(a, b)| (a, b, false));
            up.chain(down).collect()
        } else {
            if !check(&self.prod_path(u, u)) {
                return None;
            }
            t.path_decomposition(u, v, false)
                .into_iter()
                .map(|(a, b)| (a, b, a > b))
                .collect()
        };
        // 上り区間で lid が i の位置まで登ったときの到達点: 頂点ならその頂点、辺なら辺の上端
        let up_end = |i: usize| {
            if EDGE {
                t.parent[t.order[i]].unwrap()
            } else {
                t.order[i]
            }
        };
        let mut u = u;
        let mut val = MM::M::identity();
        for (a, b, up) in segs {
            let x = self.get_prod(a, b);
            let next = MM::M::binary_operation(&val, &x);
            if check(&next) {
                val = next;
                u = if up { up_end(b) } else { t.order[b] };
                continue;
            }
            // ACL の LazySegtree の max_right / min_left は値を所有で渡す(Segtree は参照)
            let check_tmp = |x: S<MM>| check(&MM::M::binary_operation(&val, &x));
            if !up {
                let i = self.seg.max_right(a, check_tmp);
                return Some(if i == a { u } else { t.order[i - 1] });
            }
            let i = self.seg_r.min_left(a + 1, check_tmp);
            return Some(if i == a + 1 { u } else { up_end(i) });
        }
        Some(v)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::base::Graph;
    use ac_library::ModInt998244353 as Mint;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn random_tree(s: &mut u64, n: usize) -> Graph<i64, false> {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            perm.swap(i, (xorshift(s) % (i as u64 + 1)) as usize);
        }
        let mut g = Graph::new(n);
        for i in 1..n {
            g.add(perm[(xorshift(s) % i as u64) as usize], perm[i], 1);
        }
        g.build();
        g
    }

    // 非可換: 一次関数の合成(長さつき)に「全部 g に代入」を作用させる
    type Aff = (Mint, Mint);
    fn comp(f: Aff, g: Aff) -> Aff {
        (f.0 * g.0, f.1 * g.0 + g.1)
    }
    fn aff_pow(mut g: Aff, mut k: usize) -> Aff {
        let mut r = (Mint::new(1), Mint::new(0));
        while k > 0 {
            if k & 1 == 1 {
                r = comp(r, g);
            }
            g = comp(g, g);
            k >>= 1;
        }
        r
    }
    struct AffLen;
    impl Monoid for AffLen {
        type S = (Aff, usize);
        fn identity() -> Self::S {
            ((Mint::new(1), Mint::new(0)), 0)
        }
        fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
            (comp(a.0, b.0), a.1 + b.1)
        }
    }
    struct AssignAff;
    impl MapMonoid for AssignAff {
        type M = AffLen;
        type F = Option<Aff>;
        fn identity_map() -> Self::F {
            None
        }
        fn mapping(f: &Self::F, x: &(Aff, usize)) -> (Aff, usize) {
            f.map_or(*x, |g| (aff_pow(g, x.1), x.1))
        }
        fn composition(f: &Self::F, g: &Self::F) -> Self::F {
            f.or(*g)
        }
    }

    // 可換: (和, 長さ) に区間加算
    struct SumLen;
    impl Monoid for SumLen {
        type S = (i64, i64);
        fn identity() -> Self::S {
            (0, 0)
        }
        fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
            (a.0 + b.0, a.1 + b.1)
        }
    }
    struct AddSum;
    impl MapMonoid for AddSum {
        type M = SumLen;
        type F = i64;
        fn identity_map() -> i64 {
            0
        }
        fn mapping(f: &i64, x: &(i64, i64)) -> (i64, i64) {
            (x.0 + f * x.1, x.1)
        }
        fn composition(f: &i64, g: &i64) -> i64 {
            f + g
        }
    }

    fn path_edges(t: &Tree<i64>, u: usize, v: usize) -> Vec<usize> {
        t.restore_path(u, v)
            .windows(2)
            .map(|w| t.v_to_e[if t.parent[w[0]] == Some(w[1]) { w[0] } else { w[1] }].unwrap())
            .collect()
    }

    #[test]
    fn lazy_tree_monoid_matches_naive() {
        let mut s = 8080u64;
        for _ in 0..8 {
            let n = 25;
            let g = random_tree(&mut s, n);
            let t = Tree::new(&g, (xorshift(&mut s) % n as u64) as usize);
            let rnd_aff = |s: &mut u64| (Mint::new(xorshift(s) % 5 + 1), Mint::new(xorshift(s) % 5));
            let mut va: Vec<Aff> = (0..n).map(|_| rnd_aff(&mut s)).collect();
            let mut ea: Vec<Aff> = (0..n - 1).map(|_| rnd_aff(&mut s)).collect();
            let mut vs: Vec<i64> = (0..n).map(|_| (xorshift(&mut s) % 3) as i64).collect();
            let mut es: Vec<i64> = (0..n - 1).map(|_| (xorshift(&mut s) % 3) as i64).collect();
            let mut tva: LazyTreeMonoid<i64, AssignAff, false> = LazyTreeMonoid::new(&t, |v| (va[v], 1));
            let mut tea: LazyTreeMonoid<i64, AssignAff, true> = LazyTreeMonoid::new(&t, |e| (ea[e], 1));
            let mut tvs: LazyTreeMonoid<i64, AddSum, false> = LazyTreeMonoid::new(&t, |v| (vs[v], 1));
            let mut tes: LazyTreeMonoid<i64, AddSum, true> = LazyTreeMonoid::new(&t, |e| (es[e], 1));
            let fold = |xs: Vec<Aff>| xs.into_iter().fold((Mint::new(1), Mint::new(0)), comp);

            for _ in 0..300 {
                let (u, v) = (
                    (xorshift(&mut s) % n as u64) as usize,
                    (xorshift(&mut s) % n as u64) as usize,
                );
                let path = t.restore_path(u, v);
                let pe = path_edges(&t, u, v);
                let sub = t.collect_subtree(u);
                let sub_e: Vec<usize> = sub.iter().filter(|&&w| w != u).map(|&w| t.v_to_e[w].unwrap()).collect();
                match xorshift(&mut s) % 4 {
                    0 => {
                        let gv = rnd_aff(&mut s);
                        tva.apply_path(u, v, Some(gv));
                        tea.apply_path(u, v, Some(gv));
                        path.iter().for_each(|&x| va[x] = gv);
                        pe.iter().for_each(|&e| ea[e] = gv);
                        let d = (xorshift(&mut s) % 3) as i64;
                        tvs.apply_path(u, v, d);
                        tes.apply_path(u, v, d);
                        path.iter().for_each(|&x| vs[x] += d);
                        pe.iter().for_each(|&e| es[e] += d);
                    }
                    1 => {
                        let d = (xorshift(&mut s) % 3) as i64;
                        tvs.apply_subtree(u, d);
                        tes.apply_subtree(u, d);
                        sub.iter().for_each(|&x| vs[x] += d);
                        sub_e.iter().for_each(|&e| es[e] += d);
                    }
                    2 => {
                        let d = (xorshift(&mut s) % 3) as i64;
                        tvs.apply_outtree(u, d);
                        tes.apply_outtree(u, d);
                        (0..n).filter(|x| !sub.contains(x)).for_each(|x| vs[x] += d);
                        (0..n - 1).filter(|e| !sub_e.contains(e)).for_each(|e| es[e] += d);
                    }
                    _ => {}
                }
                assert_eq!(tva.prod_path(u, v).0, fold(path.iter().map(|&x| va[x]).collect()));
                assert_eq!(tea.prod_path(u, v).0, fold(pe.iter().map(|&e| ea[e]).collect()));
                assert_eq!(tvs.prod_path(u, v).0, path.iter().map(|&x| vs[x]).sum::<i64>());
                assert_eq!(tes.prod_path(u, v).0, pe.iter().map(|&e| es[e]).sum::<i64>());
                assert_eq!(tvs.prod_subtree(u, None).0, sub.iter().map(|&x| vs[x]).sum::<i64>());
                assert_eq!(tes.prod_subtree(u, None).0, sub_e.iter().map(|&e| es[e]).sum::<i64>());
                let rsub: i64 = (0..n)
                    .filter(|&w| t.restore_path(w, v).contains(&u))
                    .map(|w| vs[w])
                    .sum();
                assert_eq!(tvs.prod_subtree(u, Some(v)).0, rsub);

                let k = (xorshift(&mut s) % 12) as i64;
                let (mut acc, mut last) = (0, None);
                for &x in &path {
                    acc += vs[x];
                    if acc > k {
                        break;
                    }
                    last = Some(x);
                }
                assert_eq!(tvs.max_path(|x| x.0 <= k, u, v), last);
                let (mut acc, mut last) = (0, Some(u));
                for (i, &e) in pe.iter().enumerate() {
                    acc += es[e];
                    if acc > k {
                        break;
                    }
                    last = Some(path[i + 1]);
                }
                assert_eq!(tes.max_path(|x| x.0 <= k, u, v), last);
            }
        }
    }
}
