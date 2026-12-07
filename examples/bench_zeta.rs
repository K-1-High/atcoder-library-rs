use ac_library::ModInt998244353 as Mint;
use cp_library_rs::setfunc::transform::subset_zeta;
use std::time::Instant;

fn iterative(a: &mut [Mint]) {
    let n = a.len();
    let mut h = 1;
    while h < n {
        for s in (0..n).step_by(2 * h) {
            for i in s..s + h {
                let x = a[i];
                a[i + h] += x;
            }
        }
        h *= 2;
    }
}

fn main() {
    let n = 1 << 22;
    let a: Vec<Mint> = (0..n).map(|i| Mint::new(i as u64 * 7 + 1)).collect();
    for round in 0..3 {
        let mut b = a.clone();
        let t = Instant::now();
        subset_zeta(&mut b);
        let t1 = t.elapsed();
        let mut c = a.clone();
        let t = Instant::now();
        iterative(&mut c);
        let t2 = t.elapsed();
        assert_eq!(b, c);
        println!(
            "round {round}: 2^22 の subset_zeta  再帰(移植) {:?}  ビットごとの反復 {:?}",
            t1, t2
        );
    }
}
