//! 移植元: https://maspypy.github.io/library/ds/removable_queue.hpp

use std::collections::BinaryHeap;

// region: RemovableHeap
/// 任意の要素を削除できる優先度キュー(最大ヒープ。最小にするなら `Reverse` で包む)。
/// 削除したい要素を別のヒープに積んでおき、先頭を見るときに両方の先頭が一致する間
/// 捨てる(遅延削除)。`remove` する要素は実際に入っていること。
pub struct RemovableHeap<T: Ord> {
    que: BinaryHeap<T>,
    rm: BinaryHeap<T>,
}

impl<T: Ord> Default for RemovableHeap<T> {
    fn default() -> Self {
        RemovableHeap {
            que: BinaryHeap::new(),
            rm: BinaryHeap::new(),
        }
    }
}

impl<T: Ord> RemovableHeap<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.que.len() - self.rm.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn push(&mut self, x: T) {
        self.que.push(x);
    }

    /// 入っている x を1個消す(入っていない値を渡すと、以後の結果が壊れる)。
    pub fn remove(&mut self, x: T) {
        self.rm.push(x);
    }

    fn refresh(&mut self) {
        while self.rm.peek().is_some() && self.rm.peek() == self.que.peek() {
            self.rm.pop();
            self.que.pop();
        }
    }

    pub fn peek(&mut self) -> Option<&T> {
        self.refresh();
        self.que.peek()
    }

    pub fn pop(&mut self) -> Option<T> {
        self.refresh();
        self.que.pop()
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn matches_multiset() {
        let mut s = 2718u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        let mut h = RemovableHeap::new();
        let mut ms: BTreeMap<u64, usize> = BTreeMap::new();
        for _ in 0..5000 {
            match next(4) {
                0 => {
                    let got = h.pop();
                    let want = ms.keys().next_back().copied();
                    if let Some(k) = want {
                        *ms.get_mut(&k).unwrap() -= 1;
                        if ms[&k] == 0 {
                            ms.remove(&k);
                        }
                    }
                    assert_eq!(got, want);
                }
                1 if !ms.is_empty() => {
                    // 入っている値からランダムに1つ消す
                    let keys: Vec<u64> = ms.keys().copied().collect();
                    let k = keys[next(keys.len() as u64) as usize];
                    h.remove(k);
                    *ms.get_mut(&k).unwrap() -= 1;
                    if ms[&k] == 0 {
                        ms.remove(&k);
                    }
                }
                _ => {
                    let x = next(20);
                    h.push(x);
                    *ms.entry(x).or_insert(0) += 1;
                }
            }
            assert_eq!(h.len(), ms.values().sum::<usize>());
            assert_eq!(h.peek().copied(), ms.keys().next_back().copied());
        }
    }
}
