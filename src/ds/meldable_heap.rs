//! 移植元: https://maspypy.github.io/library/ds/meldable_heap.hpp

use std::mem::swap;

// region: MeldableHeap
// 根は外では usize、ノードの中では u32 で持つ(子の番号を詰めてメモリを減らす)。
fn to_in(a: Option<usize>) -> Option<u32> {
    a.map(|a| a as u32)
}

fn to_out(a: Option<u32>) -> Option<usize> {
    a.map(|a| a as usize)
}

#[derive(Clone)]
struct MhNode<T> {
    l: Option<u32>,
    r: Option<u32>,
    x: T,
    size: u32,
    dist: u32,
}

/// 併合できる最小ヒープ(leftist heap)。`meld` / `push` / `pop` が O(log n)。
/// 根は `Option<usize>`(`None` が空)で、操作の戻り値で受け取り直す。
/// `PERSISTENT = true` なら古い根もそのまま使える。最大ヒープは `Reverse<T>` を入れる。
pub struct MeldableHeap<T, const PERSISTENT: bool> {
    nodes: Vec<MhNode<T>>,
}

impl<T: Ord + Clone, const PERSISTENT: bool> Default for MeldableHeap<T, PERSISTENT> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord + Clone, const PERSISTENT: bool> MeldableHeap<T, PERSISTENT> {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    fn new_node(&mut self, x: T) -> u32 {
        self.nodes.push(MhNode {
            l: None,
            r: None,
            x,
            size: 1,
            dist: 1,
        });
        self.nodes.len() as u32 - 1
    }

    fn copy(&mut self, a: u32) -> u32 {
        if !PERSISTENT {
            return a;
        }
        self.nodes.push(self.nodes[a as usize].clone());
        self.nodes.len() as u32 - 1
    }

    fn dist(&self, a: Option<u32>) -> u32 {
        a.map_or(0, |a| self.nodes[a as usize].dist)
    }

    fn size_of(&self, a: Option<u32>) -> u32 {
        a.map_or(0, |a| self.nodes[a as usize].size)
    }

    pub fn meld(&mut self, a: Option<usize>, b: Option<usize>) -> Option<usize> {
        to_out(self.meld_(to_in(a), to_in(b)))
    }

    fn meld_(&mut self, a: Option<u32>, b: Option<u32>) -> Option<u32> {
        let (Some(mut a), Some(mut b)) = (a, b) else {
            return a.or(b);
        };
        if self.nodes[a as usize].x > self.nodes[b as usize].x {
            swap(&mut a, &mut b);
        }
        let a = self.copy(a);
        let r = self.nodes[a as usize].r;
        let r = self.meld_(r, Some(b));
        let mut l = self.nodes[a as usize].l;
        let mut r = r;
        if self.dist(l) < self.dist(r) {
            swap(&mut l, &mut r);
        }
        let (dist, size) = (self.dist(r) + 1, 1 + self.size_of(l) + self.size_of(r));
        let n = &mut self.nodes[a as usize];
        (n.l, n.r, n.dist, n.size) = (l, r, dist, size);
        Some(a)
    }

    pub fn push(&mut self, a: Option<usize>, x: T) -> Option<usize> {
        let b = self.new_node(x);
        to_out(self.meld_(to_in(a), Some(b)))
    }

    /// 最小値を除いた根。空なら `None`。
    pub fn pop(&mut self, a: Option<usize>) -> Option<usize> {
        let n = &self.nodes[a?];
        let (l, r) = (n.l, n.r);
        to_out(self.meld_(l, r))
    }

    /// ノード a の (値, 左の子, 右の子)。ヒープの中身を値の小さい順にたどるときに使う(子の値は親以上)。
    pub fn node(&self, a: usize) -> (&T, Option<usize>, Option<usize>) {
        let n = &self.nodes[a];
        (&n.x, to_out(n.l), to_out(n.r))
    }

    pub fn top(&self, a: Option<usize>) -> Option<&T> {
        a.map(|a| &self.nodes[a].x)
    }

    pub fn len(&self, a: Option<usize>) -> usize {
        self.size_of(to_in(a)) as usize
    }

    /// 昇順に並べた全要素。
    pub fn get_all(&self, a: Option<usize>) -> Vec<T> {
        let mut out = Vec::new();
        let mut st: Vec<u32> = to_in(a).into_iter().collect();
        while let Some(v) = st.pop() {
            let n = &self.nodes[v as usize];
            out.push(n.x.clone());
            st.extend(n.l.into_iter().chain(n.r));
        }
        out.sort();
        out
    }
}
// endregion

// region: LazyMeldableHeap
#[derive(Clone)]
struct LmhNode {
    l: Option<u32>,
    r: Option<u32>,
    /// 親の値との差(根は値そのもの)。こう持つと、ヒープ全体への加算が根1つの書き換えで済む。
    x: i64,
    size: u32,
    dist: u32,
}

/// 「全要素に x を足す」ができる併合可能ヒープ(leftist heap)。`TOP_IS_MIN = false` なら最大ヒープ。
/// 根は `Option<usize>`(`None` が空)で、操作の戻り値で受け取り直す。`PERSISTENT = true` なら古い根も使える。
#[derive(Default)]
pub struct LazyMeldableHeap<const PERSISTENT: bool, const TOP_IS_MIN: bool> {
    nodes: Vec<LmhNode>,
}

impl<const PERSISTENT: bool, const TOP_IS_MIN: bool> LazyMeldableHeap<PERSISTENT, TOP_IS_MIN> {
    pub fn new() -> Self {
        Self::default()
    }

    fn new_node(&mut self, x: i64) -> u32 {
        self.nodes.push(LmhNode {
            l: None,
            r: None,
            x,
            size: 1,
            dist: 1,
        });
        self.nodes.len() as u32 - 1
    }

    fn copy(&mut self, a: u32) -> u32 {
        if !PERSISTENT {
            return a;
        }
        self.nodes.push(self.nodes[a as usize].clone());
        self.nodes.len() as u32 - 1
    }

    /// 全要素に x を足した根。
    pub fn apply(&mut self, a: Option<usize>, x: i64) -> Option<usize> {
        self.apply_(a.map(|v| v as u32), x).map(|v| v as usize)
    }

    fn apply_(&mut self, a: Option<u32>, x: i64) -> Option<u32> {
        let a = self.copy(a?);
        self.nodes[a as usize].x += x;
        Some(a)
    }

    pub fn meld(&mut self, a: Option<usize>, b: Option<usize>) -> Option<usize> {
        self.meld_add(a.map(|v| v as u32), b.map(|v| v as u32), 0, 0).map(|v| v as usize)
    }

    /// a の全要素に add_a、b の全要素に add_b を足してから併合する。
    fn meld_add(&mut self, a: Option<u32>, b: Option<u32>, add_a: i64, add_b: i64) -> Option<u32> {
        let (Some(mut a), Some(mut b)) = (a, b) else {
            let (c, add) = if a.is_some() { (a, add_a) } else { (b, add_b) };
            return if add == 0 { c } else { self.apply_(c, add) };
        };
        let (mut add_a, mut add_b) = (add_a, add_b);
        let (va, vb) = (self.nodes[a as usize].x + add_a, self.nodes[b as usize].x + add_b);
        if if TOP_IS_MIN { va > vb } else { va < vb } {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut add_a, &mut add_b);
        }
        let a = self.copy(a);
        self.nodes[a as usize].x += add_a;
        let ax = self.nodes[a as usize].x;
        let r = self.nodes[a as usize].r;
        let mut r = self.meld_add(r, Some(b), 0, add_b - ax);
        let mut l = self.nodes[a as usize].l;
        let dist = |s: &Self, c: Option<u32>| c.map_or(0, |c| s.nodes[c as usize].dist);
        if dist(self, l) < dist(self, r) {
            std::mem::swap(&mut l, &mut r);
        }
        let size = 1 + l.map_or(0, |c| self.nodes[c as usize].size) + r.map_or(0, |c| self.nodes[c as usize].size);
        let d = dist(self, r) + 1;
        let n = &mut self.nodes[a as usize];
        (n.l, n.r, n.dist, n.size) = (l, r, d, size);
        Some(a)
    }

    pub fn push(&mut self, a: Option<usize>, x: i64) -> Option<usize> {
        let b = self.new_node(x);
        self.meld_add(a.map(|v| v as u32), Some(b), 0, 0).map(|v| v as usize)
    }

    /// 先頭を除いた根。空なら `None`。
    pub fn pop(&mut self, a: Option<usize>) -> Option<usize> {
        let n = &self.nodes[a?];
        let (l, r, x) = (n.l, n.r, n.x);
        self.meld_add(l, r, x, x).map(|v| v as usize)
    }

    /// 先頭の値と、それを除いた根。空なら `None`。`top` と `pop` を 2 行に分けずに済む。
    pub fn pop_top(&mut self, a: Option<usize>) -> Option<(i64, Option<usize>)> {
        let x = self.top(a)?;
        Some((x, self.pop(a)))
    }

    pub fn top(&self, a: Option<usize>) -> Option<i64> {
        a.map(|a| self.nodes[a].x)
    }

    pub fn len(&self, a: Option<usize>) -> usize {
        a.map_or(0, |a| self.nodes[a].size as usize)
    }

    /// 取り出す順(最小ヒープなら昇順)に並べた全要素。
    pub fn get_all(&self, a: Option<usize>) -> Vec<i64> {
        let mut out = Vec::new();
        let mut st: Vec<(u32, i64)> = a.map(|a| (a as u32, 0)).into_iter().collect();
        while let Some((v, lazy)) = st.pop() {
            let n = &self.nodes[v as usize];
            out.push(n.x + lazy);
            st.extend(n.l.into_iter().chain(n.r).map(|c| (c, lazy + n.x)));
        }
        out.sort_unstable();
        if !TOP_IS_MIN {
            out.reverse();
        }
        out
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn run_lazy<const P: bool, const MIN: bool>() {
        let mut h = LazyMeldableHeap::<P, MIN>::new();
        let mut roots: Vec<Option<usize>> = vec![None; 5];
        let mut naive: Vec<Vec<i64>> = vec![vec![]; 5];
        let order = |v: &mut Vec<i64>| {
            v.sort_unstable();
            if !MIN {
                v.reverse();
            }
        };
        for _ in 0..3000 {
            let i = rng(5) as usize;
            match rng(5) {
                0 => {
                    let x = rng(100) as i64;
                    roots[i] = h.push(roots[i], x);
                    naive[i].push(x);
                }
                1 => {
                    let j = rng(5) as usize;
                    // 永続では相手が残るので、併合を繰り返すと要素数が倍々に増える。大きくなったら併合しない
                    if i != j && naive[i].len() + naive[j].len() < 300 {
                        // 永続なら相手を残したまま併合できる
                        roots[i] = h.meld(roots[i], roots[j]);
                        let v = if P {
                            naive[j].clone()
                        } else {
                            std::mem::take(&mut naive[j])
                        };
                        if !P {
                            roots[j] = None;
                        }
                        naive[i].extend(v);
                    }
                }
                2 => {
                    let x = rng(21) as i64 - 10;
                    roots[i] = h.apply(roots[i], x);
                    naive[i].iter_mut().for_each(|e| *e += x);
                }
                3 => {
                    order(&mut naive[i]);
                    assert_eq!(h.top(roots[i]), naive[i].first().copied());
                    let want = naive[i].first().copied();
                    let got = h.pop_top(roots[i]);
                    assert_eq!(got.map(|t| t.0), want);
                    roots[i] = got.map_or(roots[i], |t| t.1);
                    if !naive[i].is_empty() {
                        naive[i].remove(0);
                    }
                }
                _ => {
                    order(&mut naive[i]);
                    assert_eq!(h.get_all(roots[i]), naive[i]);
                    assert_eq!(h.len(roots[i]), naive[i].len());
                }
            }
        }
    }

    #[test]
    fn lazy_naive() {
        run_lazy::<false, true>();
        run_lazy::<false, false>();
        run_lazy::<true, true>();
        run_lazy::<true, false>();
    }

    #[test]
    fn max_heap_with_reverse() {
        use std::cmp::Reverse;
        let mut h = MeldableHeap::<Reverse<u64>, false>::new();
        let mut roots: Vec<Option<usize>> = vec![None; 3];
        let mut naive: Vec<Vec<u64>> = vec![vec![]; 3];
        for _ in 0..2000 {
            let i = rng(3) as usize;
            match rng(3) {
                0 => {
                    let x = rng(100);
                    roots[i] = h.push(roots[i], Reverse(x));
                    naive[i].push(x);
                }
                1 => {
                    let j = rng(3) as usize;
                    if i != j {
                        roots[i] = h.meld(roots[i], roots[j]);
                        roots[j] = None;
                        let v = std::mem::take(&mut naive[j]);
                        naive[i].extend(v);
                    }
                }
                _ => {
                    // Reverse を入れると、top が最大値になる
                    assert_eq!(h.top(roots[i]).map(|r| r.0), naive[i].iter().max().copied());
                    if let Some(p) = naive[i].iter().position(|&v| Some(v) == naive[i].iter().max().copied()) {
                        naive[i].remove(p);
                    }
                    roots[i] = h.pop(roots[i]);
                }
            }
        }
    }

    #[test]
    fn naive() {
        let mut h = MeldableHeap::<u64, false>::new();
        let mut roots: Vec<Option<usize>> = vec![None; 5];
        let mut naive: Vec<Vec<u64>> = vec![vec![]; 5];
        for _ in 0..3000 {
            let i = rng(5) as usize;
            match rng(3) {
                0 => {
                    let x = rng(100);
                    roots[i] = h.push(roots[i], x);
                    naive[i].push(x);
                }
                1 => {
                    let j = rng(5) as usize;
                    if i != j {
                        roots[i] = h.meld(roots[i], roots[j]);
                        roots[j] = None;
                        let v = std::mem::take(&mut naive[j]);
                        naive[i].extend(v);
                    }
                }
                _ => {
                    naive[i].sort();
                    assert_eq!(h.top(roots[i]), naive[i].first());
                    if !naive[i].is_empty() {
                        naive[i].remove(0);
                    }
                    roots[i] = h.pop(roots[i]);
                }
            }
            naive[i].sort();
            assert_eq!(h.get_all(roots[i]), naive[i]);
            assert_eq!(h.len(roots[i]), naive[i].len());
        }
    }

    #[test]
    fn persistent() {
        let mut h = MeldableHeap::<u64, true>::new();
        let a = h.push(None, 3);
        let b = h.push(a, 1);
        let c = h.pop(b);
        let d = h.meld(b, c);
        assert_eq!(h.get_all(a), vec![3]);
        assert_eq!(h.get_all(b), vec![1, 3]);
        assert_eq!(h.get_all(c), vec![3]);
        assert_eq!(h.get_all(d), vec![1, 3, 3]);
    }
}
