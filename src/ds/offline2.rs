//! 移植元: https://maspypy.github.io/library/ds/offline_query/coefficient_query_2d.hpp
//! ほか mo_3d.hpp, offline_set_intersection.hpp, range_xor_basis_query.hpp

use rustc_hash::FxHashMap;
use std::ops::{Add, Mul, Sub};

// region: CoefficientQuery2d
/// 疎な 2 変数多項式 f(x, y) = Σ c x^a y^b に対して、[x^p y^q] f / ((1-x)^A (1-y)^B) をまとめて求める。
/// A = B = 1 なら「点に加算、左下の長方形の和」、A = B = 2 なら「長方形加算、長方形和」の部品になる。
/// A, B は 1 以上 3 以下。`STATIC = true` なら加算を全部済ませてから取得するとみなし、
/// false なら呼んだ順(取得より前の加算だけが効く)で答える。
pub struct CoefficientQuery2d<T, const A: usize, const B: usize, const STATIC: bool> {
    /// (x, y, 係数, 取得なら番号)
    query: Vec<(i64, i64, T, Option<usize>)>,
    nsum: usize,
}

impl<T, const A: usize, const B: usize, const STATIC: bool> Default for CoefficientQuery2d<T, A, B, STATIC>
where
    T: Copy + Default + PartialEq + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + From<i64>,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const A: usize, const B: usize, const STATIC: bool> CoefficientQuery2d<T, A, B, STATIC>
where
    T: Copy + Default + PartialEq + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + From<i64>,
{
    pub fn new() -> Self {
        assert!((1..=3).contains(&A) && (1..=3).contains(&B));
        CoefficientQuery2d { query: vec![], nsum: 0 }
    }

    /// f に c x^x y^y を足す。
    pub fn add_query(&mut self, x: i64, y: i64, c: T) {
        if c != T::default() {
            self.query.push((x, y, c, None));
        }
    }

    /// [x^p y^q] を聞く。
    pub fn sum_query(&mut self, p: i64, q: i64) {
        self.query.push((p, q, T::default(), Some(self.nsum)));
        self.nsum += 1;
    }

    /// x(x-1)/2 を、割り算なし・あふれなしで T に直す。
    fn tri(x: i64) -> T {
        if x % 2 == 0 {
            T::from(x / 2) * T::from(x - 1)
        } else {
            T::from(x) * T::from((x - 1) / 2)
        }
    }

    /// binom(x, 0), binom(x, 1), binom(x, 2)
    fn comb_array(x: i64, n: usize) -> [T; 3] {
        let mut s = [T::from(1), T::from(x), T::default()];
        if n == 3 {
            s[2] = Self::tri(x);
        }
        s
    }

    /// [t^x] t^b (1-t)^(-n) を binom(x, k) の線形結合で表したときの係数
    fn coef_array(b: i64, n: usize) -> [T; 3] {
        let z = T::default();
        match n {
            1 => [T::from(1), z, z],
            2 => [T::from(1 - b), T::from(1), z],
            _ => [Self::tri(b - 1), T::from(2 - b), T::from(1)],
        }
    }

    fn calc_static(&self, add_i: &[usize], get_i: &[usize], ans: &mut [T]) {
        if add_i.is_empty() || get_i.is_empty() {
            return;
        }
        let mut ys: Vec<i64> = add_i.iter().map(|&q| self.query[q].1).collect();
        ys.sort_unstable();
        ys.dedup();
        let m = ys.len();
        let w = A * B;
        let mut bit = vec![T::default(); (m + 1) * w];
        let mut ptr = 0;
        for &q in get_i {
            let (a, b, _, qid) = self.query[q];
            while ptr < add_i.len() && self.query[add_i[ptr]].0 <= a {
                let (a2, b2, c, _) = self.query[add_i[ptr]];
                ptr += 1;
                let (cx, cy) = (Self::coef_array(a2, A), Self::coef_array(b2, B));
                let mut k = ys.partition_point(|&y| y < b2) + 1;
                while k <= m {
                    for i in 0..A {
                        for j in 0..B {
                            bit[k * w + B * i + j] = bit[k * w + B * i + j] + cx[i] * cy[j] * c;
                        }
                    }
                    k += k & k.wrapping_neg();
                }
            }
            let (cx, cy) = (Self::comb_array(a, A), Self::comb_array(b, B));
            let mut k = ys.partition_point(|&y| y <= b);
            let mut res = T::default();
            while k > 0 {
                for i in 0..A {
                    for j in 0..B {
                        res = res + bit[k * w + B * i + j] * cx[i] * cy[j];
                    }
                }
                k &= k - 1;
            }
            let qid = qid.unwrap();
            ans[qid] = ans[qid] + res;
        }
    }

    /// 取得を呼んだ順の答え。
    pub fn calc(&self) -> Vec<T> {
        let mut ans = vec![T::default(); self.nsum];
        let q = self.query.len();
        let key = |i: &usize| self.query[*i].0;
        if STATIC {
            let (mut add, mut get): (Vec<usize>, Vec<usize>) = (0..q).partition(|&i| self.query[i].3.is_none());
            add.sort_by_key(key);
            get.sort_by_key(key);
            self.calc_static(&add, &get, &mut ans);
        } else if q > 0 {
            self.dfs(0, q, &mut ans);
        }
        ans
    }

    /// [l, r) の加算と取得を、それぞれ x の昇順にして返す。前半の加算を後半の取得に効かせる。
    fn dfs(&self, l: usize, r: usize, ans: &mut [T]) -> (Vec<usize>, Vec<usize>) {
        if r == l + 1 {
            return if self.query[l].3.is_none() {
                (vec![l], vec![])
            } else {
                (vec![], vec![l])
            };
        }
        let m = (l + r) / 2;
        let (add1, get1) = self.dfs(l, m, ans);
        let (add2, get2) = self.dfs(m, r, ans);
        self.calc_static(&add1, &get2, ans);
        let merge = |a: Vec<usize>, b: Vec<usize>| {
            let mut res = Vec::with_capacity(a.len() + b.len());
            let (mut i, mut j) = (0, 0);
            while i < a.len() || j < b.len() {
                if j == b.len() || (i < a.len() && self.query[a[i]].0 <= self.query[b[j]].0) {
                    res.push(a[i]);
                    i += 1;
                } else {
                    res.push(b[j]);
                    j += 1;
                }
            }
            res
        };
        (merge(add1, add2), merge(get1, get2))
    }
}
// endregion

// region: Mo3d
/// 時刻つき Mo が状態に指示する操作。区間は [l, r)、時刻 t は「0 番から t-1 番までの変更が効いている」。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mo3dOp {
    AddLeft(usize),
    AddRight(usize),
    RemoveLeft(usize),
    RemoveRight(usize),
    /// t 番の変更をかける。今の区間は [l, r)
    AddChange {
        t: usize,
        l: usize,
        r: usize,
    },
    /// t 番の変更を戻す。今の区間は [l, r)
    RemoveChange {
        t: usize,
        l: usize,
        r: usize,
    },
    Query(usize),
}

/// 1 点更新つきの Mo(時刻 t・左端 l・右端 r の 3 次元)。全体で O(N^(5/3)) 回ほどの移動。
/// 座標は 2^20 未満。
#[derive(Default)]
pub struct Mo3d {
    query: Vec<(usize, usize, usize)>,
}

impl Mo3d {
    pub fn new() -> Self {
        Self::default()
    }

    /// 「t 個の変更をかけたあとの [l, r)」を聞く。
    pub fn add_query(&mut self, t: usize, l: usize, r: usize) {
        self.query.push((t, l, r));
    }

    fn order(&self, block_sz: usize) -> Vec<usize> {
        const K: i64 = 1 << 20;
        let q = self.query.len();
        // 時刻のブロック → 左端のブロック → 右端 の順に並べる。奇数番目のブロックは逆向きにたどり、
        // 端から端へ戻る移動を省く
        let key: Vec<i64> = self
            .query
            .iter()
            .map(|&(t, l, r)| {
                let (t, l) = ((t / block_sz) as i64, (l / block_sz) as i64);
                let mut x = r as i64;
                if l & 1 == 1 {
                    x = -x;
                }
                x += l * K;
                if t & 1 == 1 {
                    x = -x;
                }
                x + t * K * K
            })
            .collect();
        let mut ord: Vec<usize> = (0..q).collect();
        ord.sort_by_key(|&i| key[i]);
        let qs = &self.query;
        let cost =
            |a: usize, b: usize| qs[a].0.abs_diff(qs[b].0) + qs[a].1.abs_diff(qs[b].1) + qs[a].2.abs_diff(qs[b].2);
        // 近くの数個を入れ替えて移動量が減るなら入れ替える(定数倍の改善で、なくても正しい)
        for k in 0..q.saturating_sub(5) {
            if cost(ord[k], ord[k + 2]) + cost(ord[k + 1], ord[k + 3])
                < cost(ord[k], ord[k + 1]) + cost(ord[k + 2], ord[k + 3])
            {
                ord.swap(k + 1, k + 2);
            }
            if cost(ord[k], ord[k + 3]) + cost(ord[k + 1], ord[k + 4])
                < cost(ord[k], ord[k + 1]) + cost(ord[k + 3], ord[k + 4])
            {
                ord.swap(k + 1, k + 3);
            }
        }
        ord
    }

    /// `block_sz` が `None` なら Q^(2/3) を使う。
    pub fn calc(&self, block_sz: Option<usize>, mut f: impl FnMut(Mo3dOp)) {
        let block_sz = block_sz.unwrap_or_else(|| {
            let q = self.query.len().max(1) as u128;
            let mut b = 1u128;
            while b * b * b < q * q {
                b += 1;
            }
            b as usize
        });
        let (mut t, mut l, mut r) = (0, 0, 0);
        for qid in self.order(block_sz) {
            let (nt, nl, nr) = self.query[qid];
            while l > nl {
                l -= 1;
                f(Mo3dOp::AddLeft(l));
            }
            while r < nr {
                f(Mo3dOp::AddRight(r));
                r += 1;
            }
            while l < nl {
                f(Mo3dOp::RemoveLeft(l));
                l += 1;
            }
            while r > nr {
                r -= 1;
                f(Mo3dOp::RemoveRight(r));
            }
            while t < nt {
                f(Mo3dOp::AddChange { t, l, r });
                t += 1;
            }
            while t > nt {
                t -= 1;
                f(Mo3dOp::RemoveChange { t, l, r });
            }
            f(Mo3dOp::Query(qid));
        }
    }
}
// endregion

// region: OfflineSetIntersection
/// 集合 S[0], ..., S[N-1] に対して、|S[i] ∩ S[j]| をまとめて答える。
/// 要素数の合計を M として O(M sqrt(Q) / 8) ほど。多くの集合に入る要素は 64 個ずつビットにまとめて数える。
pub struct OfflineSetIntersection {
    n: usize,
    key: FxHashMap<u64, u32>,
    dat: Vec<(u32, u32)>,
    query_id: FxHashMap<(u32, u32), u32>,
    unique_query: Vec<(u32, u32)>,
    ids: Vec<u32>,
}

impl OfflineSetIntersection {
    /// n: 集合の個数
    pub fn new(n: usize) -> Self {
        OfflineSetIntersection {
            n,
            key: FxHashMap::default(),
            dat: vec![],
            query_id: FxHashMap::default(),
            unique_query: vec![],
            ids: vec![],
        }
    }

    /// S[i] に x を入れる。同じ (i, x) を 2 回入れないこと。
    pub fn add(&mut self, i: usize, x: u64) {
        assert!(i < self.n);
        let k = self.key.len() as u32;
        let k = *self.key.entry(x).or_insert(k);
        self.dat.push((i as u32, k));
    }

    /// |S[i] ∩ S[j]| を聞く。
    pub fn query(&mut self, i: usize, j: usize) {
        assert!(i < self.n && j < self.n);
        let p = (i.min(j) as u32, i.max(j) as u32);
        let id = self.unique_query.len() as u32;
        let id = *self.query_id.entry(p).or_insert(id);
        if id as usize == self.unique_query.len() {
            self.unique_query.push(p);
        }
        self.ids.push(id);
    }

    /// 聞いた順の答え。
    pub fn calc(&self) -> Vec<usize> {
        let n = self.n;
        let k = self.key.len();
        let q = self.unique_query.len();
        // 入っている集合が b 個以上の要素は 64 個ずつビットで数え、未満の要素は集合ごとに直接数える
        let b = ((q as f64).sqrt() / 8.0) as u32;
        let mut freq = vec![0u32; k];
        for &(_, x) in &self.dat {
            freq[x as usize] += 1;
        }
        let heavy: Vec<usize> = (0..k).filter(|&x| freq[x] >= b).collect();
        // (行の数, (行, 値) の列) から CSR を作る
        let csr = |rows: usize, items: &mut dyn Iterator<Item = (u32, u32)>| -> (Vec<u32>, Vec<u32>) {
            let items: Vec<(u32, u32)> = items.collect();
            let mut ptr = vec![0u32; rows + 1];
            for &(i, _) in &items {
                ptr[i as usize + 1] += 1;
            }
            for i in 0..rows {
                ptr[i + 1] += ptr[i];
            }
            let mut pos = ptr.clone();
            let mut dat = vec![0u32; items.len()];
            for &(i, v) in &items {
                dat[pos[i as usize] as usize] = v;
                pos[i as usize] += 1;
            }
            (ptr, dat)
        };
        // s_to_x は多くの集合に入らない要素だけ
        let (sx_ptr, sx) = csr(n, &mut self.dat.iter().filter(|&&(_, x)| freq[x as usize] < b).copied());
        let (xs_ptr, xs) = csr(k, &mut self.dat.iter().map(|&(i, x)| (x, i)));
        let (sq_ptr, sq) = csr(
            n,
            &mut self.unique_query.iter().enumerate().map(|(qi, &(i, _))| (i, qi as u32)),
        );
        let row = |ptr: &[u32], i: usize| ptr[i] as usize..ptr[i + 1] as usize;

        let mut ans = vec![0usize; q];
        {
            let mut a = vec![0u64; n];
            let mut vis = vec![];
            for chunk in heavy.chunks(64) {
                vis.clear();
                for (bit, &x) in chunk.iter().enumerate() {
                    for &i in &xs[row(&xs_ptr, x)] {
                        a[i as usize] ^= 1u64 << bit;
                        vis.push(i);
                    }
                }
                for (qi, &(i, j)) in self.unique_query.iter().enumerate() {
                    ans[qi] += (a[i as usize] & a[j as usize]).count_ones() as usize;
                }
                for &i in &vis {
                    a[i as usize] = 0;
                }
            }
        }
        let mut a = vec![0u32; n];
        for i in 0..n {
            if row(&sx_ptr, i).is_empty() || row(&sq_ptr, i).is_empty() {
                continue;
            }
            for &x in &sx[row(&sx_ptr, i)] {
                for &j in &xs[row(&xs_ptr, x as usize)] {
                    a[j as usize] += 1;
                }
            }
            for &qi in &sq[row(&sq_ptr, i)] {
                ans[qi as usize] += a[self.unique_query[qi as usize].1 as usize] as usize;
            }
            for &x in &sx[row(&sx_ptr, i)] {
                for &j in &xs[row(&xs_ptr, x as usize)] {
                    a[j as usize] -= 1;
                }
            }
        }
        self.ids.iter().map(|&id| ans[id as usize]).collect()
    }
}
// endregion

// region: RangeXorBasisQuery
/// 書き換えの無い列の区間 [l, r) の xor 基底をまとめて求める。右端を伸ばしながら、
/// 各ビットの基底に「できるだけ右の位置のもの」を残していく。値は 2^log 未満。
pub struct RangeXorBasisQuery<'a> {
    a: &'a [u64],
    log: usize,
    q: usize,
    query: Vec<Vec<(usize, usize)>>,
}

impl<'a> RangeXorBasisQuery<'a> {
    pub fn new(a: &'a [u64], log: usize) -> Self {
        RangeXorBasisQuery {
            a,
            log,
            q: 0,
            query: vec![vec![]; a.len() + 1],
        }
    }

    /// 区間 [l, r) を聞く。番号は呼んだ順。
    pub fn query(&mut self, l: usize, r: usize) {
        assert!(l <= r && r <= self.a.len());
        self.query[r].push((self.q, l));
        self.q += 1;
    }

    /// 各クエリについて `f(番号, 基底)` を呼ぶ。基底は最上位ビットの大きい順。
    pub fn calc(&self, mut f: impl FnMut(usize, &[u64])) {
        // d[k] = (最上位ビットが k の基底, それを作るのに使った最も左の位置 + 1)。0 なら無い
        let mut d: Vec<(u64, usize)> = (0..self.log).map(|k| (1u64 << k, 0)).collect();
        let mut basis = vec![];
        for i in 0..=self.a.len() {
            for &(qid, l) in &self.query[i] {
                basis.clear();
                for k in (0..self.log).rev() {
                    if d[k].1 > l {
                        basis.push(d[k].0);
                    }
                }
                f(qid, &basis);
            }
            if i == self.a.len() {
                break;
            }
            let mut p = (self.a[i], i + 1);
            for k in (0..self.log).rev() {
                if p.0 & (1 << k) == 0 {
                    continue;
                }
                if p.1 > d[k].1 {
                    std::mem::swap(&mut p, &mut d[k]);
                }
                p.0 ^= d[k].0;
            }
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn binom(n: i64, k: i64) -> i64 {
        if n < k || k < 0 {
            return 0;
        }
        (0..k).fold(1, |acc, i| acc * (n - i) / (i + 1))
    }

    fn run_coef<const A: usize, const B: usize, const STATIC: bool>() {
        for _ in 0..200 {
            let mut cq = CoefficientQuery2d::<i64, A, B, STATIC>::new();
            let mut adds: Vec<(i64, i64, i64, usize)> = vec![];
            let mut want_q: Vec<(i64, i64, usize)> = vec![];
            for t in 0..rng(30) as usize {
                let (x, y) = (rng(12) as i64 - 4, rng(12) as i64 - 4);
                if rng(2) == 0 {
                    let c = rng(7) as i64 - 3;
                    cq.add_query(x, y, c);
                    adds.push((x, y, c, t));
                } else {
                    cq.sum_query(x, y);
                    want_q.push((x, y, t));
                }
            }
            let want: Vec<i64> = want_q
                .iter()
                .map(|&(p, q, t)| {
                    adds.iter()
                        .filter(|&&(a, b, _, s)| a <= p && b <= q && (STATIC || s < t))
                        .map(|&(a, b, c, _)| {
                            c * binom(p - a + A as i64 - 1, A as i64 - 1) * binom(q - b + B as i64 - 1, B as i64 - 1)
                        })
                        .sum()
                })
                .collect();
            assert_eq!(cq.calc(), want);
        }
    }

    #[test]
    fn coefficient_query_2d_matches_naive() {
        run_coef::<1, 1, true>();
        run_coef::<2, 2, true>();
        run_coef::<3, 1, true>();
        run_coef::<1, 3, false>();
        run_coef::<2, 3, false>();
        run_coef::<3, 3, false>();
        // 大きい座標でもあふれない(mod で)
        use ac_library::ModInt998244353 as Mint;
        let mut cq = CoefficientQuery2d::<Mint, 3, 3, true>::new();
        cq.add_query(0, 0, Mint::new(1));
        let p = 3_000_000_000i64;
        cq.sum_query(p, 1);
        let c = Mint::new(p + 2) * Mint::new(p + 1) / Mint::new(2);
        assert_eq!(cq.calc(), [c * Mint::new(3)]);
    }

    #[test]
    fn mo_3d_matches_naive() {
        for _ in 0..200 {
            let n = 1 + rng(20) as usize;
            let a0: Vec<usize> = (0..n).map(|_| rng(5) as usize).collect();
            let changes: Vec<(usize, usize)> = (0..rng(15))
                .map(|_| (rng(n as u64) as usize, rng(5) as usize))
                .collect();
            let mut mo = Mo3d::new();
            let mut qs = vec![];
            for _ in 0..rng(30) {
                let t = rng(changes.len() as u64 + 1) as usize;
                let (x, y) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
                qs.push((t, x.min(y), x.max(y)));
                mo.add_query(t, x.min(y), x.max(y));
            }
            // 区間の中の種類数
            let mut a = a0.clone();
            let mut old = vec![0; changes.len()];
            let mut cnt = [0i32; 5];
            let mut kinds = 0;
            let mut ans = vec![0; qs.len()];
            let block = if rng(2) == 0 { None } else { Some(1 + rng(5) as usize) };
            mo.calc(block, |op| {
                let add = |v: usize, d: i32, cnt: &mut [i32; 5], kinds: &mut i32| {
                    if d == 1 && cnt[v] == 0 {
                        *kinds += 1;
                    }
                    cnt[v] += d;
                    if d == -1 && cnt[v] == 0 {
                        *kinds -= 1;
                    }
                };
                match op {
                    Mo3dOp::AddLeft(i) | Mo3dOp::AddRight(i) => add(a[i], 1, &mut cnt, &mut kinds),
                    Mo3dOp::RemoveLeft(i) | Mo3dOp::RemoveRight(i) => add(a[i], -1, &mut cnt, &mut kinds),
                    Mo3dOp::AddChange { t, l, r } => {
                        let (i, v) = changes[t];
                        old[t] = a[i];
                        if l <= i && i < r {
                            add(a[i], -1, &mut cnt, &mut kinds);
                            add(v, 1, &mut cnt, &mut kinds);
                        }
                        a[i] = v;
                    }
                    Mo3dOp::RemoveChange { t, l, r } => {
                        let i = changes[t].0;
                        if l <= i && i < r {
                            add(a[i], -1, &mut cnt, &mut kinds);
                            add(old[t], 1, &mut cnt, &mut kinds);
                        }
                        a[i] = old[t];
                    }
                    Mo3dOp::Query(q) => ans[q] = kinds,
                }
            });
            for (q, &(t, l, r)) in qs.iter().enumerate() {
                let mut b = a0.clone();
                for &(i, v) in &changes[..t] {
                    b[i] = v;
                }
                let mut s = b[l..r].to_vec();
                s.sort();
                s.dedup();
                assert_eq!(ans[q], s.len() as i32);
            }
        }
    }

    #[test]
    fn offline_set_intersection_matches_naive() {
        for it in 0..200 {
            let n = 1 + rng(10) as usize;
            let kinds = 1 + rng(if it % 2 == 0 { 10 } else { 300 });
            let sets: Vec<Vec<u64>> = (0..n)
                .map(|_| (0..kinds).filter(|_| rng(3) == 0).map(|x| x * 1_000_000_007).collect())
                .collect();
            let mut s = OfflineSetIntersection::new(n);
            for (i, set) in sets.iter().enumerate() {
                for &x in set {
                    s.add(i, x);
                }
            }
            let nq = rng(if it % 3 == 0 { 2000 } else { 30 });
            let qs: Vec<(usize, usize)> = (0..nq)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize))
                .collect();
            for &(i, j) in &qs {
                s.query(i, j);
            }
            let want: Vec<usize> = qs
                .iter()
                .map(|&(i, j)| sets[i].iter().filter(|x| sets[j].contains(x)).count())
                .collect();
            assert_eq!(s.calc(), want);
        }
    }

    #[test]
    fn range_xor_basis_matches_naive() {
        for _ in 0..300 {
            let n = rng(20) as usize;
            let log = 1 + rng(6) as usize;
            let a: Vec<u64> = (0..n).map(|_| rng(1 << log)).collect();
            let mut rq = RangeXorBasisQuery::new(&a, log);
            let mut qs = vec![];
            for _ in 0..30 {
                let (x, y) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
                qs.push((x.min(y), x.max(y)));
                rq.query(x.min(y), x.max(y));
            }
            let span = |v: &[u64]| {
                let mut can = vec![false; 1 << log];
                can[0] = true;
                for &x in v {
                    for s in 0..1usize << log {
                        if can[s] {
                            can[s ^ x as usize] = true;
                        }
                    }
                    // 閉じるまで回す
                    for s in 0..1usize << log {
                        if can[s] {
                            can[s ^ x as usize] = true;
                        }
                    }
                }
                can
            };
            let mut seen = 0;
            rq.calc(|qid, basis| {
                seen += 1;
                let (l, r) = qs[qid];
                let want = span(&a[l..r]);
                assert_eq!(span(basis), want);
                assert_eq!(1usize << basis.len(), want.iter().filter(|&&b| b).count());
            });
            assert_eq!(seen, 30);
        }
    }
}
