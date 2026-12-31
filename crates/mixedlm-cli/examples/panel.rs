use mixedlm_core::{balanced::fit_balanced, EstimationMethod};
use std::{error::Error, fs, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let raw = fs::read_to_string("panel.csv")?;
    let mut y = Vec::new();
    let mut prev = "";
    let mut width = 0;
    let mut start = 0;
    for line in raw.lines().skip(1) {
        let (day, value) = line.split_once(',').ok_or("expected day,y")?;
        if day != prev {
            if !prev.is_empty() {
                if width == 0 {
                    width = y.len();
                }
                if prev >= day || y.len() - start != width {
                    return Err("unbalanced or unsorted".into());
                }
            }
            prev = day;
            start = y.len();
        }
        y.push(value.parse::<f64>()?);
    }
    if y.len() - start != width {
        return Err("incomplete group".into());
    }
    let clock = Instant::now();
    let fit = fit_balanced(&y, width, EstimationMethod::Reml)?;
    let ms = clock.elapsed().as_secs_f64() * 1000.;
    println!(
        "{} {} {} {} {}",
        ms,
        fit.intercept,
        fit.group_variance,
        fit.residual_variance,
        fit.log_lik / y.len() as f64
    );
    Ok(())
}
