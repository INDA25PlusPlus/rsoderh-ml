use std::fmt::Display;

use ndarray::{Array1, ArrayView1, Axis};

#[derive(Clone, Copy, PartialEq, PartialOrd, Debug, Default)]
pub struct Percentage(f32);

impl Percentage {
    pub fn from_ratio(ratio: f32) -> Self {
        Self(ratio * 100.)
    }

    pub fn ratio(&self) -> f32 {
        self.0 / 100.
    }

    pub fn percentage(&self) -> f32 {
        self.0
    }
}

impl Display for Percentage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)?;
        f.write_str("%")
    }
}

pub fn sigmoid(input: f32) -> f32 {
    // f32::exp is non-deterministic accross platforms. :(
    1. / (1. + (-input).exp())
}

/// Computes d_sigmoid(x) / d_x.
pub fn sigmoid_derivative(input: f32) -> f32 {
    let sigmoid_output = sigmoid(input);
    sigmoid_output * (1. - sigmoid_output)
}

pub fn mean_square_error(values: ArrayView1<f32>, expected: ArrayView1<f32>) -> f32 {
    (&expected - &values).mapv_into(|value| value * value).sum() / values.len() as f32
}

/// Note: d_<variable> is the partial derivative symbol in front of <variable>.
/// ```text
/// Let
///   N = number of elements in values.
///   expected = "an N vector"
///   values = "an N vector"
///   MSE = "mean square error"
///   error = MSE(values, expected) (a scalar)
/// ```
///
/// This function computes d_error / d_values (as a vector over the components)
pub fn mean_square_error_derivative(
    values: ArrayView1<f32>,
    expected: ArrayView1<f32>,
) -> Array1<f32> {
    (&expected - &values) * (2. / values.len_of(Axis(0)) as f32)
    // (&values - &expected) * 2.
}
