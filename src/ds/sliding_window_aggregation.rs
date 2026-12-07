//! 移植元: https://maspypy.github.io/library/ds/sliding_window_aggregation.hpp

use ac_library::Monoid;

// region: Swag
/// Sliding Window Aggregation。キューに要素を出し入れしながら、中身全体の積を
/// ならし O(1) で求める。モノイドは非可換でもよい(積は入れた順)。
/// 右側は「入れた要素」と「その累積積」、左側は「取り出す側の累積積(後ろから)」を持ち、
/// 左側が空になったら右側をまとめて左側に移す。逆元は要らない。
pub struct Swag<M: Monoid> {
    dat: Vec<M::S>,
    dat_l: Vec<M::S>,
    cum_l: Vec<M::S>,
    cum_r: M::S,
}

impl<M: Monoid> Default for Swag<M> {
    fn default() -> Self {
        Swag {
            dat: Vec::new(),
            dat_l: Vec::new(),
            cum_l: vec![M::identity()],
            cum_r: M::identity(),
        }
    }
}

impl<M: Monoid> Swag<M> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.dat_l.len() + self.dat.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 末尾に入れる。
    pub fn push(&mut self, x: M::S) {
        self.cum_r = M::binary_operation(&self.cum_r, &x);
        self.dat.push(x);
    }

    /// 先頭を捨てる。捨てた値が要るなら `pop_front`。
    pub fn pop(&mut self) {
        assert!(!self.is_empty(), "空の Swag から pop した");
        self.pop_front();
    }

    /// 先頭を取り出して返す。空なら None。窓から抜ける要素で別の集計も更新したいときに使う。
    pub fn pop_front(&mut self) -> Option<M::S> {
        if self.is_empty() {
            return None;
        }
        if self.dat_l.is_empty() {
            // 左側が空: 右側の要素を後ろから累積して左側に移す
            while let Some(x) = self.dat.pop() {
                let c = M::binary_operation(&x, self.cum_l.last().unwrap());
                self.cum_l.push(c);
                self.dat_l.push(x);
            }
            self.cum_r = M::identity();
        }
        self.cum_l.pop();
        self.dat_l.pop()
    }

    /// 中身全体の積(先頭から順)。
    pub fn prod(&self) -> M::S {
        M::binary_operation(self.cum_l.last().unwrap(), &self.cum_r)
    }
}
// endregion

// region: SwagDeque
/// 両端から出し入れできる SWAG。積はならし O(1)。片側が空になったら残りを半分ずつに
/// 分け直す。定数倍は `Swag` より重いので、キューで足りるなら `Swag` を使う。
pub struct SwagDeque<M: Monoid> {
    dat_l: Vec<M::S>,
    dat_r: Vec<M::S>,
    cum_l: Vec<M::S>,
    cum_r: Vec<M::S>,
}

impl<M: Monoid> Default for SwagDeque<M> {
    fn default() -> Self {
        SwagDeque {
            dat_l: Vec::new(),
            dat_r: Vec::new(),
            cum_l: vec![M::identity()],
            cum_r: vec![M::identity()],
        }
    }
}

impl<M: Monoid> SwagDeque<M> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.dat_l.len() + self.dat_r.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn push_back(&mut self, x: M::S) {
        let c = M::binary_operation(self.cum_r.last().unwrap(), &x);
        self.cum_r.push(c);
        self.dat_r.push(x);
    }

    pub fn push_front(&mut self, x: M::S) {
        let c = M::binary_operation(&x, self.cum_l.last().unwrap());
        self.cum_l.push(c);
        self.dat_l.push(x);
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn pop_front(&mut self) -> Option<M::S> {
        // 1個だけのとき rebuild しても片側が空のままなので、先に処理する
        if self.len() <= 1 {
            let x = self.front().cloned();
            self.clear();
            return x;
        }
        if self.dat_l.is_empty() {
            self.rebuild();
        }
        self.cum_l.pop();
        self.dat_l.pop()
    }

    pub fn pop_back(&mut self) -> Option<M::S> {
        // 1個だけのとき rebuild しても片側が空のままなので、先に処理する
        if self.len() <= 1 {
            let x = self.back().cloned();
            self.clear();
            return x;
        }
        if self.dat_r.is_empty() {
            self.rebuild();
        }
        self.cum_r.pop();
        self.dat_r.pop()
    }

    pub fn front(&self) -> Option<&M::S> {
        self.dat_l.last().or_else(|| self.dat_r.first())
    }

    pub fn back(&self) -> Option<&M::S> {
        self.dat_r.last().or_else(|| self.dat_l.first())
    }

    pub fn prod(&self) -> M::S {
        M::binary_operation(self.cum_l.last().unwrap(), self.cum_r.last().unwrap())
    }

    /// 全要素を並べ直し、前半を左、後半を右に積み直す。
    fn rebuild(&mut self) {
        let mut xs = std::mem::take(&mut self.dat_l);
        xs.reverse();
        xs.append(&mut self.dat_r);
        self.clear();
        let m = xs.len() / 2;
        let right = xs.split_off(m);
        xs.into_iter().rev().for_each(|x| self.push_front(x));
        right.into_iter().for_each(|x| self.push_back(x));
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alg::monoid::Affine;
    use ac_library::ModInt998244353 as Mint;
    use std::collections::VecDeque;

    type A = Affine<Mint>;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn swag_matches_vecdeque() {
        let mut s = 5555u64;
        let mut q: Swag<A> = Swag::new();
        let mut d: SwagDeque<A> = SwagDeque::new();
        let mut naive: VecDeque<(Mint, Mint)> = VecDeque::new();
        let mut naive_d: VecDeque<(Mint, Mint)> = VecDeque::new();
        let fold = |v: &VecDeque<(Mint, Mint)>| v.iter().fold(A::identity(), |a, b| A::binary_operation(&a, b));
        for _ in 0..5000 {
            let x = (Mint::new(xorshift(&mut s) % 7 + 1), Mint::new(xorshift(&mut s) % 7));
            match xorshift(&mut s) % 3 {
                0 if !naive.is_empty() => {
                    if s % 2 == 0 {
                        q.pop();
                        naive.pop_front();
                    } else {
                        assert_eq!(q.pop_front(), naive.pop_front());
                    }
                }
                _ => {
                    q.push(x);
                    naive.push_back(x);
                }
            }
            assert_eq!(q.len(), naive.len());
            assert_eq!(q.prod(), fold(&naive));

            match xorshift(&mut s) % 5 {
                0 => assert_eq!(d.pop_front(), naive_d.pop_front()),
                1 => assert_eq!(d.pop_back(), naive_d.pop_back()),
                2 => {
                    d.push_front(x);
                    naive_d.push_front(x);
                }
                _ => {
                    d.push_back(x);
                    naive_d.push_back(x);
                }
            }
            assert_eq!(d.len(), naive_d.len());
            assert_eq!(d.front(), naive_d.front());
            assert_eq!(d.back(), naive_d.back());
            assert_eq!(d.prod(), fold(&naive_d));
        }
        while q.pop_front().is_some() {}
        assert!(q.is_empty() && q.pop_front().is_none());
    }
}
