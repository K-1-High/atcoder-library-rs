//! 移植元: https://maspypy.github.io/library/linalg/xor/vector_space.hpp

// region: XorVectorSpace
/// xor で閉じた集合(F_2 上のベクトル空間)の基底。値は u64 の下位 MAX_DIM ビット。
/// `dat[k]` は最上位ビットが k の基底(無ければ 0)。`norm` が真なら簡約階段形
/// (各基底の最上位ビットが、他の基底では 0)で、k 番目・個数の問い合わせに使う。
#[derive(Clone, Copy, Debug)]
pub struct XorVectorSpace<const MAX_DIM: usize> {
    dim: usize,
    dat: [u64; MAX_DIM],
    norm: bool,
}

impl<const MAX_DIM: usize> Default for XorVectorSpace<MAX_DIM> {
    fn default() -> Self {
        Self {
            dim: 0,
            dat: [0; MAX_DIM],
            norm: true,
        }
    }
}

impl<const MAX_DIM: usize> XorVectorSpace<MAX_DIM> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// 基底(大きい順)
    pub fn to_vec(&self) -> Vec<u64> {
        self.dat.iter().rev().copied().filter(|&x| x != 0).collect()
    }

    /// v を足す。空間が広がれば、基底に入れた値を `Some` で返す(すでに作れる値なら `None`)。
    /// `keep_normalized` なら簡約階段形を保つ(その分遅い)。
    pub fn add_element(&mut self, mut v: u64, keep_normalized: bool) -> Option<u64> {
        for i in (0..MAX_DIM).rev() {
            v = v.min(v ^ self.dat[i]);
        }
        if v == 0 {
            return None;
        }
        let k = v.ilog2() as usize;
        if keep_normalized {
            assert!(self.norm);
            for i in k + 1..MAX_DIM {
                self.dat[i] = self.dat[i].min(self.dat[i] ^ v);
            }
        } else {
            self.norm = false;
        }
        self.dat[k] = v;
        self.dim += 1;
        Some(v)
    }

    pub fn normalize(&mut self) {
        if self.norm {
            return;
        }
        self.norm = true;
        for i in 0..MAX_DIM {
            if self.dat[i] == 0 {
                continue;
            }
            for j in i + 1..MAX_DIM {
                self.dat[j] = self.dat[j].min(self.dat[j] ^ self.dat[i]);
            }
        }
    }

    /// v が空間に入っているか(基底の xor で作れるか)
    pub fn contains(&self, mut v: u64) -> bool {
        for i in (0..MAX_DIM).rev() {
            v = v.min(v ^ self.dat[i]);
        }
        v == 0
    }

    /// 空間の元のうち x 未満のものの個数。
    pub fn lower_bound(&mut self, x: u64) -> u64 {
        self.normalize();
        let mut d = self.dim;
        let (mut ans, mut now) = (0u64, 0u64);
        for i in (0..MAX_DIM).rev() {
            if self.dat[i] == 0 {
                continue;
            }
            d -= 1;
            if (now ^ self.dat[i]) < x {
                ans += 1 << d;
                now ^= self.dat[i];
            }
        }
        ans + (now < x) as u64
    }

    /// 空間の元を小さい順に並べたときの k 番目(0-indexed)。k < 2^dim。
    pub fn kth(&mut self, k: u64) -> u64 {
        assert!(self.dim >= 64 || k < 1 << self.dim);
        self.normalize();
        let (mut d, mut ans) = (0, 0);
        for i in 0..MAX_DIM {
            if self.dat[i] == 0 {
                continue;
            }
            if k & (1 << d) != 0 {
                ans ^= self.dat[i];
            }
            d += 1;
        }
        ans
    }

    /// 空間の元 e についての `xor_val ^ e` の最大値。
    pub fn get_max(&self, xor_val: u64) -> u64 {
        self.dat.iter().rev().fold(xor_val, |r, &x| r.max(r ^ x))
    }

    /// 空間の元 e についての `xor_val ^ e` の最小値。
    pub fn get_min(&self, xor_val: u64) -> u64 {
        self.dat.iter().rev().fold(xor_val, |r, &x| r.min(r ^ x))
    }

    /// 2つの空間の和(両方の元の xor で作れるもの全体)。
    pub fn merge(mut x: Self, mut y: Self, keep_normalized: bool) -> Self {
        if x.dim < y.dim {
            std::mem::swap(&mut x, &mut y);
        }
        for v in y.dat {
            x.add_element(v, keep_normalized);
        }
        x
    }

    /// 2つの空間の共通部分。MAX_DIM <= 32。
    /// (v, v) と (0, w) を並べた 2 倍の長さのベクトルを掃き出し、後ろ半分が消えたものの前半を集める。
    pub fn intersection(x: &Self, y: &Self) -> Self {
        assert!(MAX_DIM <= 32);
        let mut z = [0u64; 64];
        let mut put = |mut v: u64| {
            for i in (0..2 * MAX_DIM).rev() {
                v = v.min(v ^ z[i]);
            }
            if v != 0 {
                z[v.ilog2() as usize] = v;
            }
        };
        x.dat.iter().filter(|&&v| v != 0).for_each(|&v| put(v | v << MAX_DIM));
        y.dat.iter().filter(|&&v| v != 0).for_each(|&v| put(v << MAX_DIM));
        let mut ans = Self::new();
        for &v in &z[..MAX_DIM] {
            if v != 0 {
                ans.add_element(v, false);
            }
        }
        ans
    }

    /// 直交補空間(空間のどの元との内積 popcount(v & w) も偶数になる w の全体)。次元は MAX_DIM - dim。
    pub fn orthogonal_space(&mut self, keep_normalized: bool) -> Self {
        self.normalize();
        // t[j] = 基底を行に並べた行列の j 列目
        let t = xor_transpose(MAX_DIM, MAX_DIM, &self.dat);
        let mut ans = Self::new();
        for j in (0..MAX_DIM).rev() {
            // 簡約階段形なので、基底の先頭ビットでない列 j ごとに解が1つ決まる
            if t[j] & (1 << j) == 0 {
                ans.add_element(1 << j | t[j], keep_normalized);
            }
        }
        ans
    }
}

/// n 行 m 列の 0/1 行列(行を u64 で持つ。n, m <= 64)の転置。$O((n + m) \log(n + m))$。
/// https://github.com/dsnet/matrix-transpose
pub fn xor_transpose(n: usize, m: usize, a: &[u64]) -> Vec<u64> {
    assert!(n.max(m) <= 64 && a.len() == n);
    let log = n.max(m).next_power_of_two().trailing_zeros() as usize;
    let mut a = a.to_vec();
    a.resize(1 << log, 0);
    let mut width = 1usize << log;
    let mut mask = 1u64;
    for i in 0..log {
        mask |= mask << (1 << i);
    }
    for t in 0..log {
        width >>= 1;
        mask ^= mask >> width;
        for i in 0..1 << t {
            for j in 0..width {
                let (x, y) = (width * 2 * i + j, width * (2 * i + 1) + j);
                a[x] ^= (a[y] << width) & mask;
                a[y] ^= (a[x] & mask) >> width;
                a[x] ^= (a[y] << width) & mask;
            }
        }
    }
    a.resize(m, 0);
    a
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        for _ in 0..300 {
            let mut sp = XorVectorSpace::<6>::new();
            let mut set = vec![false; 64];
            set[0] = true;
            let keep = rng(2) == 0;
            let mut half = XorVectorSpace::<6>::new();
            for step in 0..rng(6) {
                let v = rng(64);
                let grew = !set[v as usize];
                assert_eq!(sp.contains(v), !grew);
                assert_eq!(sp.add_element(v, keep).is_some(), grew);
                if step % 2 == 0 {
                    half.add_element(v, false);
                }
                let cur: Vec<usize> = (0..64).filter(|&i| set[i]).collect();
                cur.iter().for_each(|&i| set[i ^ v as usize] = true);
            }
            let elems: Vec<u64> = (0..64).filter(|&i| set[i as usize]).collect();
            assert_eq!(1 << sp.dim(), elems.len());
            let x = rng(64);
            assert_eq!(sp.get_max(x), elems.iter().map(|e| e ^ x).max().unwrap());
            assert_eq!(sp.get_min(x), elems.iter().map(|e| e ^ x).min().unwrap());
            assert_eq!(sp.lower_bound(x), elems.iter().filter(|&&e| e < x).count() as u64);
            for (k, &e) in elems.iter().enumerate() {
                assert_eq!(sp.kth(k as u64), e);
            }
            // 部分空間との和は元の空間に戻る
            let m = XorVectorSpace::merge(half, sp, false);
            assert_eq!(m.dim(), sp.dim());
            assert!(elems.iter().all(|&e| m.contains(e)));
        }
    }

    #[test]
    fn intersection_orthogonal_transpose() {
        fn span(b: &[u64]) -> Vec<bool> {
            let mut set = vec![false; 64];
            set[0] = true;
            for &v in b {
                let cur: Vec<usize> = (0..64).filter(|&i| set[i]).collect();
                cur.iter().for_each(|&i| set[i ^ v as usize] = true);
            }
            set
        }
        for _ in 0..500 {
            let (mut x, mut y) = (XorVectorSpace::<6>::new(), XorVectorSpace::<6>::new());
            for _ in 0..rng(6) {
                x.add_element(rng(64), false);
            }
            for _ in 0..rng(6) {
                y.add_element(rng(64), rng(2) == 0 && y.norm);
            }
            let (sx, sy) = (span(&x.to_vec()), span(&y.to_vec()));
            let z = XorVectorSpace::intersection(&x, &y);
            let sz = span(&z.to_vec());
            for v in 0..64 {
                assert_eq!(sz[v], sx[v] && sy[v]);
            }
            let o = x.orthogonal_space(rng(2) == 0);
            assert_eq!(o.dim(), 6 - x.dim());
            let so = span(&o.to_vec());
            for w in 0..64u64 {
                let orth = (0..64u64)
                    .filter(|&v| sx[v as usize])
                    .all(|v| (v & w).count_ones() % 2 == 0);
                assert_eq!(so[w as usize], orth);
            }
            let (n, m) = (1 + rng(64) as usize, 1 + rng(64) as usize);
            let a: Vec<u64> = (0..n).map(|_| crate::random::rng_64() & (!0 >> (64 - m))).collect();
            let b = xor_transpose(n, m, &a);
            assert_eq!(b.len(), m);
            for i in 0..n {
                for j in 0..m {
                    assert_eq!(a[i] >> j & 1, b[j] >> i & 1);
                }
            }
        }
    }
}
