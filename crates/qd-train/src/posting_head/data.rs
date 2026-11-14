//! A head's train rows: standardisation, the outputs a head has, and class weights
//! (`head_recipe.standardization`, `.classes`, `.class_weights`).

/// A std below this is set to 1.
pub const STD_FLOOR: f64 = 1e-6;

/// Standardised train rows: `x` is `n x d` row-major, `y[i]` an output index below `k`.
pub struct Design {
    pub n: usize,
    pub d: usize,
    pub k: usize,
    pub x: Vec<f64>,
    pub y: Vec<usize>,
}

impl Design {
    pub fn new(d: usize, k: usize, x: Vec<f64>, y: Vec<usize>) -> Result<Self, String> {
        if d == 0 || !x.len().is_multiple_of(d) || x.len() / d != y.len() {
            return Err(format!(
                "a design of {} values and {} labels is not n x {d}",
                x.len(),
                y.len()
            ));
        }
        if let Some(bad) = y.iter().position(|&v| v >= k) {
            return Err(format!("label {bad} is not one of {k} outputs"));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("a design value is not finite".into());
        }
        Ok(Self {
            n: y.len(),
            d,
            k,
            x,
            y,
        })
    }

    pub fn row(&self, i: usize) -> &[f64] {
        &self.x[i * self.d..(i + 1) * self.d]
    }
}

/// Per-dimension mean and population std (ddof 0) of the rows a head trains on.
#[derive(Clone, Debug, PartialEq)]
pub struct Standardizer {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

impl Standardizer {
    /// Mean and std over `rows` (`n x d`, f32 as cached), accumulated in f64 in row order.
    pub fn fit(rows: &[f32], d: usize) -> Result<Self, String> {
        if d == 0 || rows.is_empty() || !rows.len().is_multiple_of(d) {
            return Err(format!("{} values are not rows of width {d}", rows.len()));
        }
        let n = (rows.len() / d) as f64;
        let mut mean = vec![0.0f64; d];
        for r in rows.chunks_exact(d) {
            for (m, &v) in mean.iter_mut().zip(r) {
                *m += f64::from(v);
            }
        }
        for m in mean.iter_mut() {
            *m /= n;
        }
        let mut var = vec![0.0f64; d];
        for r in rows.chunks_exact(d) {
            for ((s, &v), m) in var.iter_mut().zip(r).zip(&mean) {
                let e = f64::from(v) - m;
                *s += e * e;
            }
        }
        let std = var
            .iter()
            .map(|s| {
                let v = (s / n).sqrt();
                if v < STD_FLOOR { 1.0 } else { v }
            })
            .collect();
        Ok(Self { mean, std })
    }

    /// `(x - mean) / std` of every row, in f64.
    pub fn apply(&self, rows: &[f32]) -> Result<Vec<f64>, String> {
        let d = self.mean.len();
        if !rows.len().is_multiple_of(d) {
            return Err(format!("{} values are not rows of width {d}", rows.len()));
        }
        let mut out = Vec::with_capacity(rows.len());
        for r in rows.chunks_exact(d) {
            for ((&v, m), s) in r.iter().zip(&self.mean).zip(&self.std) {
                out.push((f64::from(v) - m) / s);
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("a standardised value is not finite".into());
        }
        Ok(out)
    }
}

/// Which fixture options a head has an output for: those with at least one train row, in
/// fixture order. An option without one has no output (probability 0) and is listed.
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs {
    /// Fixture option index of each output, ascending.
    pub options: Vec<usize>,
    /// Fixture options with no train row.
    pub absent: Vec<usize>,
    pub n_options: usize,
}

impl Outputs {
    /// From each train row's fixture option index. Returns the outputs and each row's output.
    pub fn from_labels(labels: &[usize], n_options: usize) -> Result<(Self, Vec<usize>), String> {
        let mut seen = vec![false; n_options];
        for &l in labels {
            *seen.get_mut(l).ok_or_else(|| {
                format!("option {l} is not one of the slot's {n_options} options")
            })? = true;
        }
        let options: Vec<usize> = (0..n_options).filter(|&o| seen[o]).collect();
        let absent: Vec<usize> = (0..n_options).filter(|&o| !seen[o]).collect();
        let mut at = vec![usize::MAX; n_options];
        for (i, &o) in options.iter().enumerate() {
            at[o] = i;
        }
        let y = labels.iter().map(|&l| at[l]).collect();
        Ok((
            Self {
                options,
                absent,
                n_options,
            },
            y,
        ))
    }

    /// The output of fixture option `o`, if the head has one.
    pub fn output_of(&self, o: usize) -> Option<usize> {
        self.options.iter().position(|&v| v == o)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weighting {
    None,
    InverseFrequency,
}

impl Weighting {
    pub fn name(self) -> &'static str {
        match self {
            Weighting::None => "none",
            Weighting::InverseFrequency => "inverse_frequency",
        }
    }
}

/// `w(c)` per output: 1, or `N / (K * n_c)` over the `K` outputs (every output has a row).
pub fn class_weights(y: &[usize], k: usize, weighting: Weighting) -> Result<Vec<f64>, String> {
    let mut count = vec![0usize; k];
    for &c in y {
        *count
            .get_mut(c)
            .ok_or_else(|| format!("output {c} is not one of {k}"))? += 1;
    }
    match weighting {
        Weighting::None => Ok(vec![1.0; k]),
        Weighting::InverseFrequency => {
            if let Some(c) = count.iter().position(|&n| n == 0) {
                return Err(format!("output {c} has no train row"));
            }
            let n = y.len() as f64;
            Ok(count.iter().map(|&nc| n / (k as f64 * nc as f64)).collect())
        }
    }
}

/// Each row's weight `w(y_i)`.
pub fn row_weights(y: &[usize], class_w: &[f64]) -> Vec<f64> {
    y.iter().map(|&c| class_w[c]).collect()
}
