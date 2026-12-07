//! 移植元: https://maspypy.github.io/library/seq/ の
//! common_interval_decomposition, kth_root_permutation, rsk_correspondence, permutation_group_basis,
//! hook_length_formula, domino_standard_tableaux, count_grid_path, sidon_sequence

use crate::modint::binomial::{Binomial, primitive_root};
use crate::nt::prime::is_prime;
use crate::poly::ntt::{convolution, middle_product};
use ac_library::{LazySegtree, MapMonoid, Min, Modulus, StaticModInt};

// region: CommonIntervalDecomposition
/// 区間 min・区間加算(`CommonIntervalDecomposition` の中で使う)。
pub struct CidMinAdd;
impl MapMonoid for CidMinAdd {
    type M = Min<i32>;
    type F = i32;
    fn identity_map() -> i32 {
        0
    }
    fn mapping(f: &i32, x: &i32) -> i32 {
        if *x == i32::MAX { *x } else { x + f }
    }
    fn composition(f: &i32, g: &i32) -> i32 {
        f + g
    }
}

/// 分解の木のノード。添字の区間 [l, r) の値が、ちょうど [lo, hi) を埋めている。
#[derive(Clone, Debug, Default)]
pub struct CidNode {
    pub ch: Vec<usize>,
    /// 子を左から順に見ると値の区間が増えていく(どの連続する子の和集合も共通区間)。
    pub inc: bool,
    /// 子を左から順に見ると値の区間が減っていく。
    pub dec: bool,
    pub l: usize,
    pub r: usize,
    pub lo: usize,
    pub hi: usize,
}

impl CidNode {
    pub fn is_leaf(&self) -> bool {
        self.r == self.l + 1
    }
    /// 葉でも inc / dec でもないノード(子を 2 個以上まとめても、全部でない限り共通区間にならない)。
    pub fn is_prime(&self) -> bool {
        !self.is_leaf() && !self.inc && !self.dec
    }
}

/// 順列の共通区間分解(permutation tree / 析合树)。
/// 「値が連続した範囲になる添字の区間」全体を、木の形で表す。$O(N \log N)$。
pub struct CommonIntervalDecomposition {
    pub nodes: Vec<CidNode>,
    pub root: usize,
}

impl CommonIntervalDecomposition {
    /// p は 0..n の順列(n >= 1)。
    pub fn new(p: &[usize]) -> Self {
        let n = p.len();
        assert!(n >= 1);
        // seg[l] = (max - min) - (i - l)。0 なら [l, i] が共通区間
        let mut seg: LazySegtree<CidMinAdd> = vec![0i32; n].into();
        let mut nodes: Vec<CidNode> = Vec::with_capacity(2 * n);
        let mut st: Vec<usize> = Vec::new();
        let (mut mi, mut ma): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        for i in 0..n {
            while let Some(&j) = mi.last().filter(|&&j| p[i] < p[j]) {
                mi.pop();
                let from = mi.last().map_or(0, |&x| x + 1);
                seg.apply_range(from..j + 1, (p[j] - p[i]) as i32);
            }
            while let Some(&j) = ma.last().filter(|&&j| p[i] > p[j]) {
                ma.pop();
                let from = ma.last().map_or(0, |&x| x + 1);
                seg.apply_range(from..j + 1, (p[i] - p[j]) as i32);
            }
            mi.push(i);
            ma.push(i);
            nodes.push(CidNode {
                ch: Vec::new(),
                inc: false,
                dec: false,
                l: i,
                r: i + 1,
                lo: p[i],
                hi: p[i] + 1,
            });
            let mut now = nodes.len() - 1;
            while let Some(&t) = st.last() {
                if nodes[t].hi == nodes[now].lo {
                    if nodes[t].inc {
                        nodes[t].ch.push(now);
                        nodes[t].r = nodes[now].r;
                        nodes[t].hi = nodes[now].hi;
                        now = t;
                    } else {
                        nodes.push(CidNode {
                            ch: vec![t, now],
                            inc: true,
                            dec: false,
                            l: nodes[t].l,
                            r: nodes[now].r,
                            lo: nodes[t].lo,
                            hi: nodes[now].hi,
                        });
                        now = nodes.len() - 1;
                    }
                    st.pop();
                    continue;
                }
                if nodes[t].lo == nodes[now].hi {
                    if nodes[t].dec {
                        nodes[t].ch.push(now);
                        nodes[t].r = nodes[now].r;
                        nodes[t].lo = nodes[now].lo;
                        now = t;
                    } else {
                        nodes.push(CidNode {
                            ch: vec![t, now],
                            inc: false,
                            dec: true,
                            l: nodes[t].l,
                            r: nodes[now].r,
                            lo: nodes[now].lo,
                            hi: nodes[t].hi,
                        });
                        now = nodes.len() - 1;
                    }
                    st.pop();
                    continue;
                }
                // 左のどこかから i までが共通区間になるなら、そこまでをまとめて prime ノードにする
                if seg.prod(0..nodes[now].l) != 0 {
                    break;
                }
                let c = nodes[now].clone();
                nodes.push(CidNode {
                    ch: vec![now],
                    inc: false,
                    dec: false,
                    ..c
                });
                now = nodes.len() - 1;
                loop {
                    let c = st.pop().unwrap();
                    nodes[now].l = nodes[c].l;
                    nodes[now].lo = nodes[now].lo.min(nodes[c].lo);
                    nodes[now].hi = nodes[now].hi.max(nodes[c].hi);
                    nodes[now].ch.push(c);
                    if nodes[now].r - nodes[now].l == nodes[now].hi - nodes[now].lo {
                        break;
                    }
                }
                nodes[now].ch.reverse();
            }
            st.push(now);
            seg.apply_range(0..i + 1, -1);
        }
        assert_eq!(st.len(), 1);
        Self { nodes, root: st[0] }
    }
}
// endregion

// region: KthRootPermutation
/// 順列 a の k 乗根(b を k 回合成すると a になる b)をひとつ求める。なければ `None`。
/// 2つ目の値は「長さの違う巡回をまとめずに作れたか」。`false` のときは解が複数ある。
/// https://atcoder.jp/contests/jag2013summer-warmingup/tasks/icpc2013summer_warmingUp_h
pub fn kth_root_permutation(k: usize, a: &[usize]) -> Option<(Vec<usize>, bool)> {
    let n = a.len();
    let mut done = vec![false; n];
    // 巡回の長さ → その長さの巡回を順につないだ列
    let mut dat = vec![Vec::new(); n + 1];
    for v in 0..n {
        if done[v] {
            continue;
        }
        let mut c = vec![v];
        while a[*c.last().unwrap()] != v {
            c.push(a[*c.last().unwrap()]);
        }
        for &x in &c {
            done[x] = true;
        }
        let len = c.len();
        dat[len].extend(c);
    }
    let mut simple = true;
    let mut ans = vec![usize::MAX; n];
    for m in (1..=n).rev() {
        // 長さ m の巡回を k 乗すると、長さ d の巡回 m / d 個に分かれる
        let d = m / num::integer::gcd(m, k);
        while dat[d].len() >= m {
            let at = dat[d].len() - m;
            let tmp = dat[d].split_off(at);
            if d < m {
                simple = false;
            }
            let mut c = vec![0; m];
            let mut p = 0;
            for i in 0..m {
                p = if i % d == 0 { i / d } else { (p + k % m) % m };
                c[p] = tmp[i];
            }
            for i in 0..m {
                ans[c[i]] = c[(i + 1) % m];
            }
        }
    }
    if ans.contains(&usize::MAX) {
        return None;
    }
    Some((ans, simple))
}
// endregion

// region: RskCorrespondence
/// RSK 対応の上から `nrow` 行だけ。(挿入タブロー P, 記録タブロー Q)。Q には「そのマスができたときの添字」が入る。
/// 行の中の位置は指数探索で探す。
pub fn rsk_correspondence_prefix(a: &[usize], nrow: usize) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let (mut x, mut y) = (vec![Vec::new(); nrow], vec![Vec::new(); nrow]);
    for (i, &a) in a.iter().enumerate() {
        let mut a = a;
        let mut col = i as i64;
        for row in 0..nrow {
            let xr: &mut Vec<usize> = &mut x[row];
            let mut r = (col + 1).min(xr.len() as i64);
            let mut l = r - 1;
            while 0 <= l && xr[l as usize] > a {
                (l, r) = (3 * l - 2 * r, l);
            }
            while l + 1 < r {
                let m = (l + r).div_euclid(2);
                if m < 0 || xr[m as usize] < a {
                    l = m;
                } else {
                    r = m;
                }
            }
            col = r;
            if col as usize == xr.len() {
                xr.push(a);
                y[row].push(i);
                break;
            }
            std::mem::swap(&mut xr[col as usize], &mut a);
        }
    }
    while x.last().is_some_and(|r| r.is_empty()) {
        x.pop();
        y.pop();
    }
    (x, y)
}

/// 順列 a(0..n)の RSK 対応 (P, Q)。上 √N 行はそのまま、残りは逆順の列の RSK が転置になることを使う。
/// 最悪 $O(N^{1.5})$(ランダムなら全部の行をふつうに作る方が速い)。
pub fn rsk_correspondence(a: &[usize]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = a.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    // m = ceil(√n)
    let m = (n - 1).isqrt() + 1;
    let (mut x1, mut y1) = rsk_correspondence_prefix(a, m);
    let rev: Vec<usize> = a.iter().rev().copied().collect();
    let rows = x1.len();
    let (x2, _) = rsk_correspondence_prefix(&rev, rows);
    let comp: Vec<usize> = a.iter().map(|&v| n - 1 - v).collect();
    let (_, y3) = rsk_correspondence_prefix(&comp, rows);
    x1.resize(x2[0].len(), Vec::new());
    y1.resize(x2[0].len(), Vec::new());
    for i in 0..x2.len() {
        for j in m..x2[i].len() {
            x1[j].push(x2[i][j]);
            y1[j].push(y3[i][j]);
        }
    }
    (x1, y1)
}
// endregion

// region: PermutationGroupBasis
// Sims filter: 生成元を「i 未満を固定して i を j へ送るもの」ごとに高々 1 個にまとめる
struct PgbFilter {
    n: usize,
    lv: usize,
    dat: Vec<Option<(Vec<u8>, Vec<u8>)>>,
}

impl PgbFilter {
    fn new(n: usize, lv: usize) -> Self {
        Self {
            n,
            lv,
            dat: vec![None; n * n],
        }
    }

    fn add(&mut self, mut p: Vec<u8>) {
        let n = self.n;
        for i in self.lv..n {
            let j = p[i] as usize;
            if j == i {
                continue;
            }
            match &self.dat[i * n + j] {
                None => {
                    let mut inv = vec![0u8; n];
                    for x in 0..n {
                        inv[p[x] as usize] = x as u8;
                    }
                    self.dat[i * n + j] = Some((p, inv));
                    return;
                }
                Some((_, inv)) => p = (0..n).map(|x| inv[p[x] as usize]).collect(),
            }
        }
    }

    fn get_all(&self) -> Vec<Vec<u8>> {
        self.dat.iter().flatten().map(|(p, _)| p.clone()).collect()
    }
}

/// 順列たちが生成する群の強生成系(Schreier-Sims)。
/// `basis[i]` は「i 未満を固定し、i を動かせる先それぞれへ送る元」の代表で、群の元は
/// g = g_0 g_1 ... g_{n-1}(g_i ∈ basis[i])とただ 1 通りに書ける。群の位数は Π |basis[i]|。
/// https://codeforces.com/blog/entry/111290
pub struct PermutationGroupBasis {
    pub n: usize,
    pub basis: Vec<Vec<Vec<u8>>>,
}

impl PermutationGroupBasis {
    /// n <= 255。`generator` は 0..n の順列たち。$O(N^5)$ 程度。
    pub fn new(n: usize, generator: &[Vec<usize>]) -> Self {
        assert!(n <= 255);
        let mut generators = PgbFilter::new(n, 0);
        for g in generator {
            assert_eq!(g.len(), n);
            generators.add(g.iter().map(|&x| x as u8).collect());
        }
        let mut basis = Vec::with_capacity(n);
        for lv in 0..n {
            let xs = generators.get_all();
            // lv の軌道と、lv をそこへ送る元
            let id: Vec<u8> = (0..n as u8).collect();
            let mut rep: Vec<Option<(Vec<u8>, Vec<u8>)>> = vec![None; n];
            rep[lv] = Some((id.clone(), id));
            let mut stack = vec![lv];
            while let Some(v) = stack.pop() {
                let p = rep[v].as_ref().unwrap().0.clone();
                for q in &xs {
                    let w = q[v] as usize;
                    if rep[w].is_some() {
                        continue;
                    }
                    let b: Vec<u8> = (0..n).map(|x| q[p[x] as usize]).collect();
                    let mut ib = vec![0u8; n];
                    for x in 0..n {
                        ib[b[x] as usize] = x as u8;
                    }
                    rep[w] = Some((b, ib));
                    stack.push(w);
                }
            }
            // Schreier の補題: 固定部分群の生成元は rep[s(u)]^{-1} s rep[u]
            let mut next = PgbFilter::new(n, lv + 1);
            let mut level = Vec::new();
            for u in lv..n {
                let Some((bu, _)) = &rep[u] else { continue };
                level.push(bu.clone());
                for s in &xs {
                    let ib = &rep[s[u] as usize].as_ref().unwrap().1;
                    next.add((0..n).map(|x| ib[s[bu[x] as usize] as usize]).collect());
                }
            }
            basis.push(level);
            generators = next;
        }
        Self { n, basis }
    }
}
// endregion

// region: HookLengthFormula requires=Binomial
/// ヤング図形(各行の長さ a、広義単調減少)の標準ヤングタブローの個数。フック長の公式を行列式の形で。$O(H^2)$。
pub fn hook_length_formula<M: Modulus>(a: &[usize], binom: &mut Binomial<StaticModInt<M>>) -> StaticModInt<M> {
    let h = a.len();
    assert!(a.windows(2).all(|w| w[0] >= w[1]));
    let n: usize = a.iter().sum();
    let a: Vec<usize> = (0..h).map(|i| a[i] + h - 1 - i).collect();
    let mut ans = binom.fact(n);
    for j in 0..h {
        for i in 0..j {
            ans *= a[i] - a[j];
        }
    }
    for &x in &a {
        ans *= binom.ifact(x);
    }
    ans
}

/// ヤング図形をドミノ(1 × 2)で順に埋めていく方法(ドミノ標準タブロー)の個数。
/// 2-商に分けると、2つのヤング図形の標準タブローの数え上げに帰着する。
pub fn domino_standard_tableaux<M: Modulus>(a: &[usize], binom: &mut Binomial<StaticModInt<M>>) -> StaticModInt<M> {
    let n = a.len();
    assert!(a.windows(2).all(|w| w[0] >= w[1]));
    let x: i64 = (0..n)
        .filter(|&i| a[i] % 2 == 1)
        .map(|i| if i % 2 == 0 { 1 } else { -1 })
        .sum();
    if x != 0 {
        return StaticModInt::raw(0);
    }
    let (mut p, mut q) = (Vec::new(), Vec::new());
    for i in (0..n).rev() {
        let v = a[i] + n - 1 - i;
        if v % 2 == 0 {
            p.push(v / 2 - p.len());
        } else {
            q.push(v / 2 - q.len());
        }
    }
    p.reverse();
    q.reverse();
    let (b, c): (usize, usize) = (p.iter().sum(), q.iter().sum());
    binom.c((b + c) as i64, b as i64) * hook_length_formula(&p, binom) * hook_length_formula(&q, binom)
}
// endregion

// region: CountGridPath requires=Binomial,Ntt
/// i 行目に a[i] 個のマスが左詰めで並ぶ(a は広義単調増加)。左上のマスから右下のマスへ、右か下に進む経路の数。
/// 0 <= x[i] < a[i] をみたす広義単調増加列 x の数え上げでもある。$O((N + M) \log^2 (N + M))$。
pub fn count_grid_path<M: Modulus>(a: &[usize]) -> StaticModInt<M> {
    type P<M> = Vec<StaticModInt<M>>;
    let n = a.len();
    assert!(n >= 1 && a[0] >= 1 && a.windows(2).all(|w| w[0] <= w[1]));
    // 境界を、右へ 1 マス(Y)と下へ 1 行(X)の列で表す
    let mut s = Vec::new();
    for i in 0..n {
        let pre = if i == 0 { 0 } else { a[i - 1] };
        s.extend(std::iter::repeat_n(b'Y', a[i] - pre));
        s.push(b'X');
    }
    let mut binom = Binomial::<StaticModInt<M>>::new(s.len());

    // 長方形の左辺(fx)と上辺(fy)から入る数を、右辺と下辺から出る数に移す
    fn calc_rect<M: Modulus>(mut fx: P<M>, mut fy: P<M>, binom: &mut Binomial<StaticModInt<M>>) -> (P<M>, P<M>) {
        if fx.is_empty() || fy.is_empty() {
            return (fx, fy);
        }
        let (nx, ny) = (fx.len(), fy.len());
        let f: P<M> = (0..nx).map(|i| binom.c((ny - 1 + i) as i64, i as i64)).collect();
        let mut gx = convolution(&f, &fx);
        gx.truncate(nx);
        let f: P<M> = (0..ny).map(|i| binom.c((nx - 1 + i) as i64, i as i64)).collect();
        let mut gy = convolution(&f, &fy);
        gy.truncate(ny);
        let fact: P<M> = (0..nx + ny - 1).map(|i| binom.fact(i)).collect();
        fx.reverse();
        for (i, v) in fx.iter_mut().enumerate() {
            *v *= binom.ifact(i);
        }
        for (j, v) in middle_product(&fact, &fx).into_iter().enumerate() {
            gy[j] += v * binom.ifact(j);
        }
        fy.reverse();
        for (i, v) in fy.iter_mut().enumerate() {
            *v *= binom.ifact(i);
        }
        for (j, v) in middle_product(&fact, &fy).into_iter().enumerate() {
            gx[j] += v * binom.ifact(j);
        }
        (gx, gy)
    }

    fn dfs<M: Modulus>(s: &[u8], fx: P<M>, fy: P<M>, binom: &mut Binomial<StaticModInt<M>>) -> (P<M>, P<M>) {
        if s.len() == 1 {
            return (fx, fy);
        }
        let (s1, s2) = s.split_at(s.len() / 2);
        let x1 = s1.iter().filter(|&&c| c == b'X').count();
        let y1 = s1.len() - x1;
        let (mut fx1, mut fy1) = (fx, fy);
        let fx2 = fx1.split_off(x1);
        let fy2 = fy1.split_off(y1);
        let (mut fx1, fy1) = dfs(s1, fx1, fy1, binom);
        let (fx2, mut fy1) = calc_rect(fx2, fy1, binom);
        let (fx2, fy2) = dfs(s2, fx2, fy2, binom);
        fx1.extend(fx2);
        fy1.extend(fy2);
        (fx1, fy1)
    }

    let zero = StaticModInt::<M>::raw(0);
    let mut fy = vec![zero; a[n - 1]];
    fy[0] = StaticModInt::raw(1);
    let (_, fy) = dfs(&s, vec![zero; n], fy, &mut binom);
    *fy.last().unwrap()
}
// endregion

// region: SidonSequence requires=IsPrime,PrimitiveRoot
/// 2つの和 a[i] + a[j](i <= j)がすべて異なる数列(シドン列)を n 個作る。
/// 素数 p > n を取り、a[i] を「mod p - 1 で i、mod p で g^i」となる数にする。値は p (p - 1) 未満。
pub struct SidonSequence {
    n: usize,
    p: u64,
    exp: Vec<u64>,
    log: Vec<u64>,
    pub a: Vec<u64>,
}

impl SidonSequence {
    pub fn new(n: usize) -> Self {
        let mut p = (n as u64 + 1).max(3);
        while !is_prime(p as usize) {
            p += 1;
        }
        let r = primitive_root(p as usize);
        let mut exp = vec![1u64; p as usize - 1];
        let mut log = vec![0u64; p as usize];
        for i in 0..p as usize - 1 {
            if i > 0 {
                exp[i] = exp[i - 1] * r as u64 % p;
            }
            log[exp[i] as usize] = i as u64;
        }
        let a = (0..n)
            .map(|i| {
                let (x, b) = (i as u64, exp[i]);
                let t = if x < b { x + p - 1 - b } else { x - b };
                (b + t * p) % (p * (p - 1))
            })
            .collect();
        Self { n, p, exp, log, a }
    }

    /// val = a[x] + a[y] となる (x, y)。なければ `None`。$O(1)$。
    pub fn query(&self, val: u64) -> Option<(usize, usize)> {
        let p = self.p;
        // g^x g^y と g^x + g^y がわかるので、2次方程式を解く
        let prod = self.exp[(val % (p - 1)) as usize];
        let sm = val % p;
        let sq = (sm * sm + 4 * (p - prod)) % p;
        if sq != 0 && self.log[sq as usize] & 1 == 1 {
            return None;
        }
        let root = if sq == 0 {
            0
        } else {
            self.exp[(self.log[sq as usize] / 2) as usize]
        };
        let (mut x, mut y) = (sm + root, sm + p - root);
        x += (x & 1) * p;
        y += (y & 1) * p;
        let (x, y) = (x / 2 % p, y / 2 % p);
        if x == 0 || y == 0 {
            return None;
        }
        let (x, y) = (self.log[x as usize] as usize, self.log[y as usize] as usize);
        (x < self.n && y < self.n && self.a[x] + self.a[y] == val).then_some((x, y))
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::{Mod998244353 as M, ModInt998244353 as Mint};
    use rustc_hash::FxHashMap;

    fn random_perm(n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for i in 1..n {
            p.swap(i, rng(i as u64 + 1) as usize);
        }
        p
    }

    #[test]
    fn common_interval() {
        for _ in 0..3000 {
            let n = 1 + rng(12) as usize;
            // 共通区間が多くなるように、塊を並べた順列も混ぜる
            let p = if rng(2) == 0 {
                random_perm(n)
            } else {
                let mut p = Vec::new();
                while p.len() < n {
                    let k = 1 + rng((n - p.len()) as u64) as usize;
                    let base = p.len();
                    let block: Vec<usize> = if rng(2) == 0 {
                        (0..k).collect()
                    } else {
                        (0..k).rev().collect()
                    };
                    p.extend(block.into_iter().map(|x| x + base));
                }
                if rng(2) == 0 {
                    p.reverse();
                }
                p
            };
            let t = CommonIntervalDecomposition::new(&p);
            let mut count = 0usize;
            let mut leaves = 0;
            let mut stack = vec![t.root];
            assert_eq!((t.nodes[t.root].l, t.nodes[t.root].r), (0, n));
            while let Some(v) = stack.pop() {
                let nd = &t.nodes[v];
                let (mn, mx) = (
                    *p[nd.l..nd.r].iter().min().unwrap(),
                    *p[nd.l..nd.r].iter().max().unwrap(),
                );
                assert_eq!((nd.lo, nd.hi), (mn, mx + 1));
                assert_eq!(nd.hi - nd.lo, nd.r - nd.l);
                if nd.is_leaf() {
                    assert!(nd.ch.is_empty());
                    leaves += 1;
                    count += 1;
                    continue;
                }
                assert!(nd.ch.len() >= 2);
                assert_eq!(t.nodes[nd.ch[0]].l, nd.l);
                assert_eq!(t.nodes[*nd.ch.last().unwrap()].r, nd.r);
                for w in nd.ch.windows(2) {
                    assert_eq!(t.nodes[w[0]].r, t.nodes[w[1]].l);
                    if nd.inc {
                        assert_eq!(t.nodes[w[0]].hi, t.nodes[w[1]].lo);
                    }
                    if nd.dec {
                        assert_eq!(t.nodes[w[0]].lo, t.nodes[w[1]].hi);
                    }
                }
                let c = nd.ch.len();
                count += if nd.is_prime() { 1 } else { c * (c - 1) / 2 };
                stack.extend(&nd.ch);
            }
            assert_eq!(leaves, n);
            let mut want = 0;
            for l in 0..n {
                let (mut mn, mut mx) = (p[l], p[l]);
                for r in l..n {
                    mn = mn.min(p[r]);
                    mx = mx.max(p[r]);
                    want += (mx - mn == r - l) as usize;
                }
            }
            assert_eq!(count, want, "{p:?}");
        }
    }

    #[test]
    fn kth_root() {
        for n in 0..=6usize {
            // 全部の順列
            let mut all = Vec::new();
            let mut p: Vec<usize> = (0..n).collect();
            fn rec(i: usize, p: &mut Vec<usize>, all: &mut Vec<Vec<usize>>) {
                if i == p.len() {
                    all.push(p.clone());
                    return;
                }
                for j in i..p.len() {
                    p.swap(i, j);
                    rec(i + 1, p, all);
                    p.swap(i, j);
                }
            }
            rec(0, &mut p, &mut all);
            for k in 1..=7u64 {
                let mut cnt: FxHashMap<Vec<usize>, usize> = FxHashMap::default();
                let pw = |b: &[usize]| {
                    let mut r: Vec<usize> = (0..n).collect();
                    for _ in 0..k {
                        r = r.iter().map(|&x| b[x]).collect();
                    }
                    r
                };
                for b in &all {
                    *cnt.entry(pw(b)).or_insert(0) += 1;
                }
                for a in &all {
                    let c = cnt.get(a).copied().unwrap_or(0);
                    match kth_root_permutation(k as usize, a) {
                        None => assert_eq!(c, 0, "{k} {a:?}"),
                        Some((b, simple)) => {
                            assert_eq!(&pw(&b), a);
                            if c == 1 {
                                assert!(simple);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rsk() {
        for _ in 0..3000 {
            let n = rng(if rng(4) == 0 { 80 } else { 12 }) as usize;
            let a = match rng(3) {
                0 => random_perm(n),
                1 => (0..n).collect(),
                _ => (0..n).rev().collect(),
            };
            let (x, y) = rsk_correspondence(&a);
            let (wx, wy) = rsk_correspondence_prefix(&a, n);
            assert_eq!(x, wx);
            assert_eq!(y, wy);
            // 行も列も増加
            for i in 0..x.len() {
                assert!(x[i].windows(2).all(|w| w[0] < w[1]));
                assert!(y[i].windows(2).all(|w| w[0] < w[1]));
                if i > 0 {
                    assert!(x[i].len() <= x[i - 1].len());
                    assert!((0..x[i].len()).all(|j| x[i - 1][j] < x[i][j] && y[i - 1][j] < y[i][j]));
                }
            }
            assert_eq!(x.iter().map(|r| r.len()).sum::<usize>(), n);
        }
    }

    #[test]
    fn permutation_group() {
        for _ in 0..300 {
            let n = 1 + rng(6) as usize;
            let gens: Vec<Vec<usize>> = (0..rng(4)).map(|_| random_perm(n)).collect();
            // 閉包を幅優先で
            let id: Vec<usize> = (0..n).collect();
            let mut seen: FxHashMap<Vec<usize>, ()> = FxHashMap::default();
            seen.insert(id.clone(), ());
            let mut que = vec![id];
            while let Some(g) = que.pop() {
                for s in &gens {
                    let h: Vec<usize> = (0..n).map(|x| s[g[x]]).collect();
                    if seen.insert(h.clone(), ()).is_none() {
                        que.push(h);
                    }
                }
            }
            let b = PermutationGroupBasis::new(n, &gens);
            let order: usize = b.basis.iter().map(|l| l.len()).product();
            assert_eq!(order, seen.len());
            for (lv, level) in b.basis.iter().enumerate() {
                let mut targets = Vec::new();
                for g in level {
                    let g: Vec<usize> = g.iter().map(|&x| x as usize).collect();
                    assert!(seen.contains_key(&g));
                    assert!((0..lv).all(|i| g[i] == i));
                    targets.push(g[lv]);
                }
                targets.sort_unstable();
                targets.dedup();
                assert_eq!(targets.len(), level.len());
            }
        }
    }

    #[test]
    fn tableaux() {
        let mut binom = Binomial::<StaticModInt<M>>::new(0);
        // ヤング図形を角から 1 マス(ドミノなら 2 マス)ずつ減らす DP
        fn syt(a: &mut Vec<usize>, memo: &mut FxHashMap<Vec<usize>, u64>) -> u64 {
            if a.iter().all(|&x| x == 0) {
                return 1;
            }
            if let Some(&v) = memo.get(a) {
                return v;
            }
            let mut res = 0;
            for i in 0..a.len() {
                if a[i] > 0 && (i + 1 == a.len() || a[i + 1] < a[i]) {
                    a[i] -= 1;
                    res += syt(a, memo);
                    a[i] += 1;
                }
            }
            memo.insert(a.clone(), res);
            res
        }
        fn domino(a: &mut Vec<usize>, memo: &mut FxHashMap<Vec<usize>, u64>) -> u64 {
            if a.iter().all(|&x| x == 0) {
                return 1;
            }
            if let Some(&v) = memo.get(a) {
                return v;
            }
            let mut res = 0;
            let h = a.len();
            for i in 0..h {
                let below = if i + 1 < h { a[i + 1] } else { 0 };
                // 横向き
                if a[i] >= 2 && a[i] - 2 >= below {
                    a[i] -= 2;
                    res += domino(a, memo);
                    a[i] += 2;
                }
                // 縦向き
                if i + 1 < h && a[i] == a[i + 1] && a[i] >= 1 {
                    let below2 = if i + 2 < h { a[i + 2] } else { 0 };
                    if a[i] - 1 >= below2 {
                        a[i] -= 1;
                        a[i + 1] -= 1;
                        res += domino(a, memo);
                        a[i] += 1;
                        a[i + 1] += 1;
                    }
                }
            }
            memo.insert(a.clone(), res);
            res
        }
        let (mut m1, mut m2) = (FxHashMap::default(), FxHashMap::default());
        for _ in 0..2000 {
            let h = rng(5) as usize;
            let mut a: Vec<usize> = (0..h).map(|_| rng(5) as usize).collect();
            a.sort_unstable_by(|x, y| y.cmp(x));
            assert_eq!(
                hook_length_formula(&a, &mut binom),
                Mint::new(syt(&mut a.clone(), &mut m1))
            );
            assert_eq!(
                domino_standard_tableaux(&a, &mut binom),
                Mint::new(domino(&mut a.clone(), &mut m2)),
                "{a:?}"
            );
        }
    }

    #[test]
    fn grid_path() {
        for _ in 0..2000 {
            let n = 1 + rng(if rng(5) == 0 { 40 } else { 7 }) as usize;
            let mut a: Vec<usize> = (0..n)
                .map(|_| 1 + rng(if rng(5) == 0 { 40 } else { 7 }) as usize)
                .collect();
            a.sort_unstable();
            let m = a[n - 1];
            let mut dp = vec![vec![Mint::new(0); m]; n];
            dp[0][0] = Mint::new(1);
            for i in 0..n {
                for j in 0..a[i] {
                    if i > 0 && j < a[i - 1] {
                        let v = dp[i - 1][j];
                        dp[i][j] += v;
                    }
                    if j > 0 {
                        let v = dp[i][j - 1];
                        dp[i][j] += v;
                    }
                }
            }
            assert_eq!(count_grid_path::<M>(&a), dp[n - 1][m - 1], "{a:?}");
        }
    }

    #[test]
    fn sidon() {
        for n in [0usize, 1, 2, 3, 5, 10, 30, 100] {
            let s = SidonSequence::new(n);
            let mut sums: FxHashMap<u64, (usize, usize)> = FxHashMap::default();
            for i in 0..n {
                for j in i..n {
                    assert!(sums.insert(s.a[i] + s.a[j], (i, j)).is_none());
                }
            }
            for (&v, &(i, j)) in &sums {
                let (x, y) = s.query(v).unwrap();
                assert_eq!((x.min(y), x.max(y)), (i, j));
            }
            for _ in 0..2000 {
                let v = rng(2 * s.p * s.p);
                assert_eq!(s.query(v).is_some(), sums.contains_key(&v));
            }
        }
    }
}
