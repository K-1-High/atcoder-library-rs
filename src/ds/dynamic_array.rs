//! 移植元: https://maspypy.github.io/library/ds/dynamic_array.hpp

// region: DynamicArray
/// 永続配列(16 分木)。`set` は書き換えた新しい版の根を返し、古い版もそのまま読める。
/// 添字の上限は決めなくてよい(深さは $\log_{16}$ 添字)。`PERSISTENT = false` なら上書きする。
pub struct DynamicArray<T, const PERSISTENT: bool> {
    x: Vec<T>,
    ch: Vec<[u32; 16]>,
    x0: T,
}

const DYNAMIC_ARRAY_NIL: u32 = u32::MAX;

impl<T: Clone, const PERSISTENT: bool> DynamicArray<T, PERSISTENT> {
    /// `default_value`: 書き込んでいない場所の値。
    pub fn new(default_value: T) -> Self {
        Self {
            x: vec![],
            ch: vec![],
            x0: default_value,
        }
    }

    /// 全部が既定値の配列(の根)。
    pub fn new_root(&mut self) -> usize {
        self.x.push(self.x0.clone());
        self.ch.push([DYNAMIC_ARRAY_NIL; 16]);
        self.x.len() - 1
    }

    /// 列から作る。
    pub fn from_slice(&mut self, dat: &[T]) -> usize {
        let root = self.new_root();
        for (i, v) in dat.iter().enumerate() {
            self.set_inner(root as u32, i, v.clone(), false);
        }
        root
    }

    pub fn get(&self, mut c: usize, mut idx: usize) -> T {
        loop {
            if c == DYNAMIC_ARRAY_NIL as usize {
                return self.x0.clone();
            }
            if idx == 0 {
                return self.x[c].clone();
            }
            c = (self.ch[c][idx & 15]) as usize;
            idx = (idx - 1) >> 4;
        }
    }

    /// 版 c の idx 番目を x にした版の根を返す。$O(\log_{16} \text{idx})$ 個のノードを作る。
    pub fn set(&mut self, c: usize, idx: usize, x: T) -> usize {
        (self.set_inner(c as u32, idx, x, PERSISTENT)) as usize
    }

    fn copy_or_new(&mut self, c: u32, make_copy: bool) -> u32 {
        if c == DYNAMIC_ARRAY_NIL {
            return (self.new_root()) as u32;
        }
        if !make_copy {
            return c;
        }
        self.x.push(self.x[c as usize].clone());
        self.ch.push(self.ch[c as usize]);
        (self.x.len() - 1) as u32
    }

    fn set_inner(&mut self, c: u32, mut idx: usize, x: T, make_copy: bool) -> u32 {
        let root = self.copy_or_new(c, make_copy);
        let mut cur = root;
        while idx != 0 {
            let k = idx & 15;
            let nx = self.copy_or_new(self.ch[cur as usize][k], make_copy);
            self.ch[cur as usize][k] = nx;
            cur = nx;
            idx = (idx - 1) >> 4;
        }
        self.x[cur as usize] = x;
        root
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn persistent_and_ephemeral() {
        for _ in 0..50 {
            let mut x = DynamicArray::<i64, true>::new(-1);
            let n = 1 + rng(300) as usize;
            let init: Vec<i64> = (0..rng(n as u64 + 1)).map(|_| rng(100) as i64).collect();
            let mut naive = init.clone();
            naive.resize(n, -1);
            let mut vers = vec![(x.from_slice(&init), naive)];
            for _ in 0..200 {
                let v = rng(vers.len() as u64) as usize;
                let i = rng(n as u64) as usize;
                if rng(2) == 0 {
                    assert_eq!(x.get(vers[v].0, i), vers[v].1[i]);
                } else {
                    let val = rng(100) as i64;
                    let root = x.set(vers[v].0, i, val);
                    let mut a = vers[v].1.clone();
                    a[i] = val;
                    vers.push((root, a));
                }
            }
            for (root, a) in &vers {
                assert!((0..n).all(|i| x.get(*root, i) == a[i]));
            }
            let mut y = DynamicArray::<u64, false>::new(0);
            let mut root = y.new_root();
            let mut naive = vec![0u64; n];
            for _ in 0..200 {
                let (i, val) = (rng(n as u64) as usize, rng(100));
                root = y.set(root, i, val);
                naive[i] = val;
                let j = rng(n as u64) as usize;
                assert_eq!(y.get(root, j), naive[j]);
            }
        }
    }
}
