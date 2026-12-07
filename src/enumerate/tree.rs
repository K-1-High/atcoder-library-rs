//! 移植元: https://maspypy.github.io/library/enumerate/ の
//! labeled_tree, unlabeled_tree, asymmetric_unlabeled_tree

use crate::enumerate::basic::enumerate_product;
use crate::graph::misc::from_prufer_code;

// region: EnumerateTree requires=EnumerateProduct,PruferCode
/// ラベルつき木 n^{n-2} 個を全部列挙する(Prüfer 列を全部試す)。`f` に辺の一覧を渡す。
/// https://codeforces.com/contest/611/problem/H
pub fn enumerate_labeled_tree(n: usize, mut f: impl FnMut(&[(usize, usize)])) {
    if n == 0 {
        return;
    }
    if n == 1 {
        f(&[]);
        return;
    }
    enumerate_product(&vec![n; n - 2], |a| {
        let mut code = a.to_vec();
        code.push(n - 1);
        f(&from_prufer_code(&code));
    });
}

// 根つき木を括弧列(1 = 下りる、0 = 上がる)の整数で表し、子の部分木を(大きさ, 番号)の非増加順に並べたものだけ作る。
// `distinct` なら同じ部分木を 2 回使わない(自己同型がない木)
struct UnlabeledTreeGen {
    dat: Vec<Vec<u64>>,
    distinct: bool,
}

impl UnlabeledTreeGen {
    // 辺を target 本にするまで、大きさ m 以下・番号 k 以降の部分木をつないでいく
    fn rec(&self, target: usize, mut m: usize, mut k: usize, now: u64, now_e: usize, out: &mut dyn FnMut(u64)) {
        if now_e == target {
            out(now);
            return;
        }
        if now_e + m > target {
            m = target - now_e;
            k = 0;
        }
        if m == 0 {
            return;
        }
        for i in k..self.dat[m].len() {
            let x = self.dat[m][i] << 1 | 1;
            self.rec(
                target,
                m,
                i + self.distinct as usize,
                now | x << (2 * now_e),
                now_e + m,
                out,
            );
        }
        self.rec(target, m - 1, 0, now, now_e, out);
    }

    // 頂点数 1..=m の根つき木を全部作る
    fn new(m: usize, distinct: bool) -> Self {
        let mut g = Self {
            dat: vec![vec![]; m + 1],
            distinct,
        };
        if m >= 1 {
            g.dat[1].push(0);
        }
        for n in 2..=m {
            let mut res = vec![];
            g.rec(n - 1, n - 1, 0, 0, 0, &mut |x| res.push(x));
            g.dat[n] = res;
        }
        g
    }
}

fn unlabeled_tree_decode(n: usize, x: u64) -> Vec<(usize, usize)> {
    let mut edges = Vec::with_capacity(n.saturating_sub(1));
    let mut path = vec![0];
    let mut p = 0;
    for i in 0..2 * n.saturating_sub(1) {
        if x & (1 << i) != 0 {
            p += 1;
            edges.push((*path.last().unwrap(), p));
            path.push(p);
        } else {
            path.pop();
        }
    }
    edges
}

type Edges = [(usize, usize)];

fn unlabeled_tree_impl(n: usize, distinct: bool, f: &mut dyn FnMut(&Edges)) {
    assert!(n <= 32);
    if n == 0 {
        return;
    }
    // 重心を根にすると、子の部分木はどれも n / 2 以下
    let m = n / 2;
    let g = UnlabeledTreeGen::new(m, distinct);
    g.rec(n - 1, (n - 1) / 2, 0, 0, 0, &mut |x| f(&unlabeled_tree_decode(n, x)));
    // 重心が 2 つ: 大きさ n / 2 の根つき木 2 つを辺でつなぐ
    if 2 * m == n {
        for i in 0..g.dat[m].len() {
            for j in 0..i + !distinct as usize {
                let (x, y) = (g.dat[m][i], g.dat[m][j] << 1 | 1);
                f(&unlabeled_tree_decode(n, x | y << (2 * (m - 1))));
            }
        }
    }
}

/// ラベルなしの木(根なし)を、同型なものを除いて全部列挙する。`f` に辺の一覧(頂点 0..n)を渡す。n <= 32。
/// n = 15 で 7741 個(5 ms)、n = 20 で 823065 個(0.4 秒)。https://oeis.org/A000055
pub fn enumerate_unlabeled_tree(n: usize, mut f: impl FnMut(&[(usize, usize)])) {
    unlabeled_tree_impl(n, false, &mut f);
}

/// 自明でない自己同型を持たない木を、同型なものを除いて全部列挙する。n <= 32。
/// https://oeis.org/A000220 , https://qoj.ac/contest/1511/problem/8215
pub fn enumerate_asymmetric_unlabeled_tree(n: usize, mut f: impl FnMut(&[(usize, usize)])) {
    unlabeled_tree_impl(n, true, &mut f);
}

/// ラベルなしの根つき木(根は頂点 0)を、同型なものを除いて全部列挙する。n <= 32。https://oeis.org/A000081
pub fn enumerate_unlabeled_rooted_tree(n: usize, mut f: impl FnMut(&[(usize, usize)])) {
    assert!(n <= 32);
    if n == 0 {
        return;
    }
    let g = UnlabeledTreeGen::new(n, false);
    for &x in &g.dat[n] {
        f(&unlabeled_tree_decode(n, x));
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Dsu;
    use std::collections::BTreeSet;

    fn adj(n: usize, es: &[(usize, usize)]) -> Vec<Vec<usize>> {
        assert_eq!(es.len() + 1, n);
        let mut a = vec![vec![]; n];
        let mut uf = Dsu::new(n);
        for &(x, y) in es {
            assert!(x < n && y < n && !uf.same(x, y));
            uf.merge(x, y);
            a[x].push(y);
            a[y].push(x);
        }
        a
    }

    // (正規形, 自己同型の個数)。同じ形の子が k 個あれば k! 通りの入れ替えがある
    fn canon(a: &[Vec<usize>], v: usize, p: usize) -> (String, u64) {
        let mut cs: Vec<(String, u64)> = a[v].iter().filter(|&&u| u != p).map(|&u| canon(a, u, v)).collect();
        cs.sort();
        let mut aut: u64 = cs.iter().map(|c| c.1).product();
        let mut i = 0;
        while i < cs.len() {
            let j = (i..cs.len()).find(|&j| cs[j].0 != cs[i].0).unwrap_or(cs.len());
            aut *= (1..=(j - i) as u64).product::<u64>();
            i = j;
        }
        (
            format!("({})", cs.iter().map(|c| c.0.as_str()).collect::<String>()),
            aut,
        )
    }

    // 根なしの正規形と自己同型の個数(重心を根にする)
    fn free_canon(a: &[Vec<usize>]) -> (String, u64) {
        let n = a.len();
        let size = |v: usize, p: usize| {
            fn go(a: &[Vec<usize>], v: usize, p: usize) -> usize {
                1 + a[v].iter().filter(|&&u| u != p).map(|&u| go(a, u, v)).sum::<usize>()
            }
            go(a, v, p)
        };
        let cent: Vec<usize> = (0..n).filter(|&v| a[v].iter().all(|&u| size(u, v) <= n / 2)).collect();
        if cent.len() == 1 {
            return canon(a, cent[0], usize::MAX);
        }
        let (x, y) = (canon(a, cent[0], cent[1]), canon(a, cent[1], cent[0]));
        let swap = if x.0 == y.0 { 2 } else { 1 };
        let (lo, hi) = if x.0 <= y.0 { (x, y) } else { (y, x) };
        (format!("{}|{}", lo.0, hi.0), lo.1 * hi.1 * swap)
    }

    #[test]
    fn labeled() {
        for n in 0..=6usize {
            let mut seen = BTreeSet::new();
            enumerate_labeled_tree(n, |es| {
                adj(n, es);
                let mut e: Vec<(usize, usize)> = es.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
                e.sort();
                assert!(seen.insert(e));
            });
            let want = match n {
                0 => 0,
                1 | 2 => 1,
                _ => n.pow(n as u32 - 2),
            };
            assert_eq!(seen.len(), want);
        }
    }

    #[test]
    fn unlabeled() {
        // ラベルつき木の全列挙から同型類を数える(n <= 7)
        for n in 1..=7usize {
            let (mut free, mut rooted, mut asym) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
            enumerate_labeled_tree(n, |es| {
                let a = adj(n, es);
                let (c, aut) = free_canon(&a);
                if aut == 1 {
                    asym.insert(c.clone());
                }
                free.insert(c);
                (0..n).for_each(|r| {
                    rooted.insert(canon(&a, r, usize::MAX).0);
                });
            });
            let collect = |rooted_mode: bool, which: usize| {
                let mut got = vec![];
                let mut push = |es: &[(usize, usize)]| {
                    let a = adj(n, es);
                    got.push(if rooted_mode {
                        canon(&a, 0, usize::MAX)
                    } else {
                        free_canon(&a)
                    });
                };
                match which {
                    0 => enumerate_unlabeled_tree(n, &mut push),
                    1 => enumerate_unlabeled_rooted_tree(n, &mut push),
                    _ => enumerate_asymmetric_unlabeled_tree(n, &mut push),
                }
                got
            };
            let set = |v: &[(String, u64)]| v.iter().map(|x| x.0.clone()).collect::<BTreeSet<_>>();
            let (f, r, s) = (collect(false, 0), collect(true, 1), collect(false, 2));
            assert_eq!((f.len(), set(&f)), (free.len(), free), "free {n}");
            assert_eq!((r.len(), set(&r)), (rooted.len(), rooted), "rooted {n}");
            assert_eq!((s.len(), set(&s)), (asym.len(), asym), "asymmetric {n}");
        }
        // 大きい n: 個数を数え上げの関数と比べ、重複がないことと自己同型の有無を正規形で確かめる
        let cnt_free = crate::graph::count::count_unlabeled_tree::<ac_library::Mod998244353>(18, false);
        let cnt_rooted = crate::graph::count::count_unlabeled_tree::<ac_library::Mod998244353>(18, true);
        for n in 8..=14usize {
            let (mut seen, mut seen_asym, mut n_asym) = (BTreeSet::new(), BTreeSet::new(), 0);
            enumerate_unlabeled_tree(n, |es| {
                let (c, aut) = free_canon(&adj(n, es));
                n_asym += (aut == 1) as usize;
                assert!(seen.insert(c));
            });
            assert_eq!(seen.len() as u32, cnt_free[n].val());
            enumerate_asymmetric_unlabeled_tree(n, |es| {
                let (c, aut) = free_canon(&adj(n, es));
                assert_eq!(aut, 1);
                assert!(seen_asym.insert(c));
            });
            assert_eq!(seen_asym.len(), n_asym);
            let mut seen_r = BTreeSet::new();
            enumerate_unlabeled_rooted_tree(n, |es| assert!(seen_r.insert(canon(&adj(n, es), 0, usize::MAX).0)));
            assert_eq!(seen_r.len() as u32, cnt_rooted[n].val());
        }
        // 括弧列が 32 bit を超える大きさ
        let mut cnt = 0u32;
        enumerate_unlabeled_rooted_tree(18, |_| cnt += 1);
        assert_eq!(cnt, cnt_rooted[18].val());
    }
}
