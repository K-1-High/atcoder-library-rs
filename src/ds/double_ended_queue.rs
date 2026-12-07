//! 移植元: https://maspypy.github.io/library/ds/double_ended_queue.hpp
//!         https://maspypy.github.io/library/ds/double_ended_queue_const_add.hpp

// region: DoubleEndedQueue
/// 最小と最大の両方を取り出せる優先度付きキュー(interval heap)。
/// 配列1本で、偶数番目が区間の下端、奇数番目が上端。親の区間が子の区間を含むように保つ。
#[derive(Clone, Debug, Default)]
pub struct DoubleEndedQueue<T> {
    dat: Vec<T>,
}

impl<T: Ord + Copy> DoubleEndedQueue<T> {
    pub fn new() -> Self {
        Self { dat: Vec::new() }
    }

    /// $O(N)$ で作る。
    pub fn from_vec(a: Vec<T>) -> Self {
        let mut res = Self { dat: a };
        for i in (0..res.dat.len()).rev() {
            res.down(i);
        }
        res
    }

    pub fn len(&self) -> usize {
        self.dat.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dat.is_empty()
    }

    pub fn clear(&mut self) {
        self.dat.clear();
    }

    pub fn min(&self) -> Option<T> {
        self.dat.first().copied()
    }

    pub fn max(&self) -> Option<T> {
        self.dat.get(1).or(self.dat.first()).copied()
    }

    pub fn push(&mut self, x: T) {
        self.dat.push(x);
        self.up();
    }

    pub fn pop_min(&mut self) -> Option<T> {
        if self.dat.is_empty() {
            return None;
        }
        let res = self.dat.swap_remove(0);
        self.down(0);
        Some(res)
    }

    pub fn pop_max(&mut self) -> Option<T> {
        if self.dat.len() <= 2 {
            return self.dat.pop();
        }
        let res = self.dat.swap_remove(1);
        self.down(1);
        Some(res)
    }

    /// 中身を順不同で。
    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        self.dat.iter().copied()
    }

    /// 添字 i の区間(i / 2 番目)の親区間 (i / 2 - 1) / 2 の、i と同じ側(偶奇)の添字。
    #[inline]
    fn parent(i: usize) -> usize {
        (i + (i & 3) - 4) / 2
    }

    fn down(&mut self, mut i: usize) {
        let n = self.dat.len();
        if i >= n {
            return;
        }
        let d = &mut self.dat;
        if i % 2 == 0 {
            loop {
                if i + 1 < n && d[i + 1] < d[i] {
                    d.swap(i, i + 1);
                }
                let (mut j, l, r) = (i, 2 * i + 2, 2 * i + 4);
                if l < n && d[l] < d[j] {
                    j = l;
                }
                if r < n && d[r] < d[j] {
                    j = r;
                }
                if i == j {
                    break;
                }
                d.swap(i, j);
                i = j;
            }
        } else {
            loop {
                if d[i] < d[i - 1] {
                    d.swap(i - 1, i);
                }
                let (mut j, mut l, mut r) = (i, 2 * i + 1, 2 * i + 3);
                if r >= n {
                    r -= 1;
                }
                if l >= n {
                    l -= 1;
                }
                if l < n && d[j] < d[l] {
                    j = l;
                }
                if r < n && d[j] < d[r] {
                    j = r;
                }
                if i == j {
                    break;
                }
                d.swap(i, j);
                i = j;
                if i % 2 == 0 {
                    break;
                }
            }
        }
    }

    fn up(&mut self) {
        let d = &mut self.dat;
        let mut i = d.len() - 1;
        // 末尾が新しい区間の下端なら、まず親区間の上端と比べて、大きければ上端側へ回す
        if 2 <= i && i % 2 == 0 {
            let p = Self::parent(i) ^ 1;
            if d[p] < d[i] {
                d.swap(i, p);
                i = p;
            }
        }
        if i % 2 == 1 && d[i] < d[i - 1] {
            d.swap(i - 1, i);
            i -= 1;
        }
        if i % 2 == 0 {
            while i >= 2 {
                let p = Self::parent(i);
                if d[i] >= d[p] {
                    break;
                }
                d.swap(p, i);
                i = p;
            }
            return;
        }
        while i >= 3 {
            let p = Self::parent(i);
            if d[p] >= d[i] {
                break;
            }
            d.swap(p, i);
            i = p;
        }
    }
}
// endregion

// region: DoubleEndedQueueConstAdd requires=DoubleEndedQueue
/// 全体に定数を足せる両端優先度付きキュー。足した量を別に持ち、出し入れのときに補正する。
#[derive(Clone, Debug, Default)]
pub struct DoubleEndedQueueConstAdd {
    que: DoubleEndedQueue<i64>,
    add: i64,
}

impl DoubleEndedQueueConstAdd {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.que.len()
    }

    pub fn is_empty(&self) -> bool {
        self.que.is_empty()
    }

    pub fn clear(&mut self) {
        self.que.clear();
        self.add = 0;
    }

    /// 全部の要素に x を足す。$O(1)$。
    pub fn add_all(&mut self, x: i64) {
        self.add += x;
    }

    pub fn min(&self) -> Option<i64> {
        self.que.min().map(|x| x + self.add)
    }

    pub fn max(&self) -> Option<i64> {
        self.que.max().map(|x| x + self.add)
    }

    pub fn push(&mut self, x: i64) {
        self.que.push(x - self.add);
    }

    pub fn pop_min(&mut self) -> Option<i64> {
        self.que.pop_min().map(|x| x + self.add)
    }

    pub fn pop_max(&mut self) -> Option<i64> {
        self.que.pop_max().map(|x| x + self.add)
    }

    pub fn iter(&self) -> impl Iterator<Item = i64> + '_ {
        self.que.iter().map(|x| x + self.add)
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        for _ in 0..500 {
            let init: Vec<i64> = (0..rng(10)).map(|_| rng(20) as i64).collect();
            let mut que = DoubleEndedQueueConstAdd {
                que: DoubleEndedQueue::from_vec(init.clone()),
                add: 0,
            };
            let mut v = init;
            for _ in 0..200 {
                match rng(6) {
                    0 | 1 => {
                        let x = rng(40) as i64 - 20;
                        que.push(x);
                        v.push(x);
                    }
                    2 => {
                        v.sort_unstable();
                        let want = if v.is_empty() { None } else { Some(v.remove(0)) };
                        assert_eq!(que.pop_min(), want);
                    }
                    3 => {
                        v.sort_unstable();
                        assert_eq!(que.pop_max(), v.pop());
                    }
                    4 => {
                        let x = rng(11) as i64 - 5;
                        que.add_all(x);
                        v.iter_mut().for_each(|y| *y += x);
                    }
                    _ => {
                        if rng(20) == 0 {
                            que.clear();
                            v.clear();
                        }
                    }
                }
                assert_eq!(que.len(), v.len());
                assert_eq!(que.min(), v.iter().min().copied());
                assert_eq!(que.max(), v.iter().max().copied());
                let mut all: Vec<i64> = que.iter().collect();
                all.sort_unstable();
                v.sort_unstable();
                assert_eq!(all, v);
            }
        }
    }
}
