//! 移植元: https://maspypy.github.io/library/ds/binary_trie.hpp

// region: BinaryTrie
#[derive(Clone, Copy, Debug)]
struct TrieNode {
    /// 親からこのノードまでに読むビット数(一本道をまとめた長さ)
    width: u32,
    /// その width ビットの値
    val: u64,
    cnt: i64,
    l: Option<u32>,
    r: Option<u32>,
}

/// 集合の版。`None` は空集合。
pub type TrieRoot = Option<u32>;

/// LOG ビットの非負整数の多重集合を、上位ビットから辿る二分木で持つ。全要素を x で xor
/// した値で見たときの k 番目・最小・最大・範囲の個数を O(LOG) で答える。
/// 枝分かれしない一本道は1つのノードにまとめる(パス圧縮)ので、ノード数は約 2n(永続なら操作ごとに O(LOG) 増える)。
/// `PERSISTENT = true` なら `add` は新しい版の根を返し、古い根もそのまま使える。
/// 集合は根(`TrieRoot`)で表し、`add` の戻り値で受け取り直す。
pub struct BinaryTrie<const LOG: u32, const PERSISTENT: bool> {
    nodes: Vec<TrieNode>,
}

impl<const LOG: u32, const PERSISTENT: bool> Default for BinaryTrie<LOG, PERSISTENT> {
    fn default() -> Self {
        assert!(0 < LOG && LOG <= 64);
        BinaryTrie { nodes: Vec::new() }
    }
}

fn mask(k: u32) -> u128 {
    (1u128 << k) - 1
}

impl<const LOG: u32, const PERSISTENT: bool> BinaryTrie<LOG, PERSISTENT> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_root(&self) -> TrieRoot {
        None
    }

    /// ノードをすべて捨てる(それまでの根はすべて使えなくなる)。
    pub fn reset(&mut self) {
        self.nodes.clear();
    }

    fn new_node(&mut self, width: u32, val: u128, cnt: i64) -> u32 {
        self.nodes.push(TrieNode {
            width,
            val: val as u64,
            cnt,
            l: None,
            r: None,
        });
        (self.nodes.len() - 1) as u32
    }

    fn copy(&mut self, c: u32) -> u32 {
        if !PERSISTENT {
            return c;
        }
        self.nodes.push(self.nodes[c as usize]);
        (self.nodes.len() - 1) as u32
    }

    fn set_child(&mut self, v: u32, go_r: bool, c: u32) {
        let n = &mut self.nodes[v as usize];
        if go_r { n.r = Some(c) } else { n.l = Some(c) }
    }

    pub fn size(&self, root: TrieRoot) -> i64 {
        root.map_or(0, |r| self.nodes[r as usize].cnt)
    }

    /// x を cnt 個足す(負なら消す。入っている個数を超えて消さないこと)。新しい版の根を返す。
    pub fn add(&mut self, root: TrieRoot, x: u64, cnt: i64) -> TrieRoot {
        assert!(LOG == 64 || x >> LOG == 0);
        let root = match root {
            Some(r) => r,
            None => self.new_node(0, 0, 0),
        };
        Some(self.add_rec(root, LOG, x as u128, cnt))
    }

    fn add_rec(&mut self, v: u32, ht: u32, val: u128, cnt: i64) -> u32 {
        let v = self.copy(v);
        self.nodes[v as usize].cnt += cnt;
        if ht == 0 {
            return v;
        }
        let go_r = val & (1 << (ht - 1)) != 0;
        let child = if go_r {
            self.nodes[v as usize].r
        } else {
            self.nodes[v as usize].l
        };
        let Some(c) = child else {
            let c = self.new_node(ht, val, cnt);
            self.set_child(v, go_r, c);
            return v;
        };
        let TrieNode {
            width: w,
            val: cval,
            cnt: ccnt,
            ..
        } = self.nodes[c as usize];
        let cval = cval as u128;
        if val >> (ht - w) == cval {
            let c = self.add_rec(c, ht - w, val & mask(ht - w), cnt);
            self.set_child(v, go_r, c);
            return v;
        }
        // 途中で分かれる: 共通部分 same ビットの新ノード n を挟み、その下に既存の c と新しい葉を付ける
        let same = w - 1 - (val >> (ht - w) ^ cval).ilog2();
        let n = self.new_node(same, cval >> (w - same), ccnt + cnt);
        let c = self.copy(c);
        self.nodes[c as usize].width = w - same;
        self.nodes[c as usize].val = (cval & mask(w - same)) as u64;
        let leaf = self.new_node(ht - same, val & mask(ht - same), cnt);
        let leaf_is_r = val & (1 << (ht - same - 1)) != 0;
        let (l, r) = if leaf_is_r { (c, leaf) } else { (leaf, c) };
        self.nodes[n as usize].l = Some(l);
        self.nodes[n as usize].r = Some(r);
        self.set_child(v, go_r, n);
        v
    }

    /// 全要素を `xor` で xor した値の昇順 k 番目(0 始まり)。xor したあとの値を返す。
    pub fn kth(&self, root: TrieRoot, k: i64, xor: u64) -> Option<u64> {
        let r = root?;
        if k < 0 || k >= self.nodes[r as usize].cnt {
            return None;
        }
        let (mut v, mut k, mut ht, mut val) = (r, k, LOG, 0u128);
        while ht > 0 {
            let n = self.nodes[v as usize];
            let (mut left, mut right) = (n.l, n.r);
            if xor & (1 << (ht - 1)) != 0 {
                std::mem::swap(&mut left, &mut right);
            }
            let sl = left.map_or(0, |c| self.nodes[c as usize].cnt);
            let c = if k < sl {
                left.unwrap()
            } else {
                k -= sl;
                right.unwrap()
            };
            let w = self.nodes[c as usize].width;
            val = val << w | self.nodes[c as usize].val as u128;
            ht -= w;
            v = c;
        }
        Some(val as u64 ^ xor)
    }

    pub fn min(&self, root: TrieRoot, xor: u64) -> Option<u64> {
        self.kth(root, 0, xor)
    }

    pub fn max(&self, root: TrieRoot, xor: u64) -> Option<u64> {
        self.kth(root, self.size(root) - 1, xor)
    }

    /// xor したあとの値が [0, upper) に入る要素の個数。
    pub fn prefix_count(&self, root: TrieRoot, upper: u128, xor: u64) -> i64 {
        root.map_or(0, |r| self.prefix_rec(r, LOG, upper, xor as u128, 0))
    }

    fn prefix_rec(&self, v: u32, ht: u32, lim: u128, xor: u128, val: u128) -> i64 {
        let now = (val << ht) ^ xor;
        if lim >> ht > now >> ht {
            return self.nodes[v as usize].cnt;
        }
        if ht == 0 || lim >> ht < now >> ht {
            return 0;
        }
        let n = self.nodes[v as usize];
        [n.l, n.r]
            .into_iter()
            .flatten()
            .map(|c| {
                let cn = self.nodes[c as usize];
                self.prefix_rec(c, ht - cn.width, lim, xor, val << cn.width | cn.val as u128)
            })
            .sum()
    }

    /// xor したあとの値が [lo, hi) に入る要素の個数。
    pub fn count(&self, root: TrieRoot, lo: u128, hi: u128, xor: u64) -> i64 {
        self.prefix_count(root, hi, xor) - self.prefix_count(root, lo.min(hi), xor)
    }

    /// (値, 個数) を値の昇順に `f` へ渡す(個数 0 の値も出ることがある)。
    pub fn enumerate(&self, root: TrieRoot, mut f: impl FnMut(u64, i64)) {
        fn dfs<const LOG: u32, const P: bool>(
            t: &BinaryTrie<LOG, P>,
            v: u32,
            val: u128,
            ht: u32,
            f: &mut impl FnMut(u64, i64),
        ) {
            let n = t.nodes[v as usize];
            if ht == 0 {
                f(val as u64, n.cnt);
                return;
            }
            for c in [n.l, n.r].into_iter().flatten() {
                let cn = t.nodes[c as usize];
                dfs(t, c, val << cn.width | cn.val as u128, ht - cn.width, f);
            }
        }
        if let Some(r) = root {
            dfs(self, r, 0, LOG, &mut f);
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const LOG: u32, const P: bool>(
        t: &BinaryTrie<LOG, P>,
        root: TrieRoot,
        naive: &[u64],
        xor: u64,
        k: i64,
        lo: u128,
        hi: u128,
    ) {
        let mut xs: Vec<u64> = naive.iter().map(|&v| v ^ xor).collect();
        xs.sort();
        assert_eq!(t.size(root), xs.len() as i64);
        assert_eq!(t.min(root, xor), xs.first().copied());
        assert_eq!(t.max(root, xor), xs.last().copied());
        assert_eq!(t.kth(root, k, xor), xs.get(k as usize).copied());
        let want = xs.iter().filter(|&&v| lo <= v as u128 && (v as u128) < hi).count() as i64;
        assert_eq!(t.count(root, lo, hi, xor), want);
        let mut en = vec![];
        t.enumerate(root, |v, c| en.extend(std::iter::repeat_n(v, c as usize)));
        let mut sorted = naive.to_vec();
        sorted.sort();
        assert_eq!(en, sorted);
    }

    #[test]
    fn matches_naive_multiset_and_keeps_old_versions() {
        let mut s = 97531u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        // LOG=6 は値の衝突が多く、LOG=64 は最上位ビットまで使う
        let mut t: BinaryTrie<6, true> = BinaryTrie::new();
        let mut u: BinaryTrie<64, false> = BinaryTrie::new();
        let (mut root, mut uroot) = (t.new_root(), u.new_root());
        let mut naive: Vec<u64> = vec![];
        let mut unaive: Vec<u64> = vec![];
        let mut versions: Vec<(TrieRoot, Vec<u64>)> = vec![];
        for _ in 0..2000 {
            if next(3) == 0 && !naive.is_empty() {
                let y = naive.swap_remove(next(naive.len() as u64) as usize);
                root = t.add(root, y, -1);
                if !unaive.is_empty() {
                    let z = unaive.swap_remove(next(unaive.len() as u64) as usize);
                    uroot = u.add(uroot, z, -1);
                }
            } else {
                let k = next(3) as i64 + 1;
                let x = next(64);
                root = t.add(root, x, k);
                naive.extend(std::iter::repeat_n(x, k as usize));
                let z = next(u64::MAX) | (next(2) << 63);
                uroot = u.add(uroot, z, 1);
                unaive.push(z);
            }
            let xor = next(64);
            let k = next(naive.len() as u64 + 2) as i64;
            let (a, b) = (next(70) as u128, next(70) as u128);
            check(&t, root, &naive, xor, k, a.min(b), a.max(b));
            let ux = next(u64::MAX);
            let k = next(unaive.len() as u64 + 2) as i64;
            let (a, b) = (next(u64::MAX) as u128, next(u64::MAX) as u128 * 2);
            check(&u, uroot, &unaive, ux, k, a.min(b), a.max(b));
            if next(10) == 0 {
                versions.push((root, naive.clone()));
            }
        }
        // 永続: 途中の版が壊れていない
        for (r, nv) in &versions {
            check(&t, *r, nv, 5, 0, 0, 64);
        }
    }
}

#[cfg(test)]
mod node_count_tests {
    use super::*;

    #[test]
    fn path_compression_keeps_about_2n_nodes() {
        let mut t: BinaryTrie<60, false> = BinaryTrie::new();
        let mut root = t.new_root();
        let n = 1000u64;
        for i in 0..n {
            root = t.add(root, i.wrapping_mul(0x9E3779B97F4A7C15) >> 4, 1);
        }
        assert_eq!(t.size(root), n as i64);
        // 根 + 葉 n 個 + 分岐 n-1 個
        assert!(t.nodes.len() as u64 <= 2 * n);
    }
}
