use chirp::vco as vco_mod;
use std::f64::consts::TAU;


#[allow(unused)]
fn main() {

    let period = 0.05;
    let fsamp = 10e3;
    let fcent = 0.0;
    let sens = 1e3;


    let mut vco = vco_mod::Vco::with_config(
        vco_mod::VcoConfig {
            center_freq: fcent,
            sensitivity: sens,
            sample_rate_hz: fsamp
        }
    ).expect("invalid vco config");

    let npts = (period * fsamp as f64).round() as usize;
    let t = linspace(0.0, period, npts);
    let idx: Vec<i64> = (0..(npts as i64)).collect();
    
    let control = vec![0.0_f64; npts];

    let angles = linspace(0.0, TAU, npts);
    let control: Vec<f64> = angles.iter().map(|&x| x.sin()).collect();

    let cout = vco.cexp(&control).expect("huh?");
    // println!("Time,Real,Imaginary");
    // for (sample, tval) in cout.iter().zip(&t) {
    //     println!("{:.5},{:.9},{:.9}", tval, sample.re, sample.im);
    // }

    
    let out = vco.square(&control, 0.5).expect("huh?");
    println!("Time,Square,Real,Imag");
    for ((tval, csample), sample) in t.iter().zip(&cout).zip(&out) {
        println!("{:.5},{:.9},{:.9},{:.9}", tval, sample, csample.re, csample.im);
    }
}

fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![start];
    }
    let step = (stop - start) / (n - 1) as f64;
    (0..n).map(|i| start + step * i as f64).collect()
}

// pub mod phase_accumulator;
// pub use phase_accumulator::PhaseAccumulator;

// pub mod vco;
// pub use vco::vco;
// pub use vco::VcoConfig;



// fn main() {
//     let mut pa = PhaseAccumulator::new();

//     println!("Phase = {:.6} degrees", pa.degrees());

//     pa.add_cycles(1.3);
//     println!("Phase = {:.6} degrees", pa.degrees());

//     pa.add_radians(1.0);
//     println!("Phase = {:.6} degrees", pa.degrees());

//     pa.add_radians(std::f64::consts::PI);
//     println!("Phase = {:.6} degrees", pa.degrees());

//     pa.add_cycles(-1.7);
//     println!("Phase = {:.6} degrees", pa.degrees());

//     pa.reset();
//     println!("Phase = {:.6} degrees", pa.degrees());

//     pa.set_cycles(0.25);
//     println!("Phase = {:.6} degrees", pa.degrees());

//     pa.add_degrees(-270);
//     println!("Phase = {:.6} degrees", pa.degrees());


//     let control = vec![0_f64; 11];
//     let cfg = VcoConfig {
//         center_freq: 0.1,
//         sensitivity: 0.05,
//         ..Default::default()
//     };
//     let (out, _) = vco(&control, &cfg);
//     for num in &out {
//         println!("{:.3} + j{:.3}, {:.3}", num.re, num.im, num.arg().to_degrees());
//     }
//     // println!("{:?}", out);
//     assert_eq!(out[0], out[10], "Did not loop perfectly back around");
// }
