use std::path::{self, PathBuf};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::{
    data::Dataset,
    math::{self, Percentage},
    neural_network::NeuralNetwork,
};

#[derive(Clone, Copy)]
pub struct ModelError {
    pub mean_square_error: f32,
    /// The accuracy, i.e. the percentage of outputs in the data set that had the correct digit
    /// as the most certain class.
    pub accuracy: Percentage,
}

pub trait Model {
    fn default_seed() -> u64
    where
        Self: Sized;
    fn model_id() -> u64
    where
        Self: Sized;

    fn new() -> Self
    where
        Self: Sized,
    {
        // Self::from_seed(Self::DEFAULT_SEED)
        Self::from_seed(Self::default_seed())
    }

    fn from_seed(seed: u64) -> Self
    where
        Self: Sized;

    #[must_use]
    fn load(&mut self) -> anyhow::Result<()>;
    #[must_use]
    fn save(&mut self) -> anyhow::Result<()>;

    fn serialization_path() -> path::PathBuf
    where
        Self: Sized,
    {
        PathBuf::from_iter(&[
            "assets",
            "models",
            &format!("model_{}.json", Self::model_id()),
        ])
    }

    fn neural_network(&self) -> Option<&NeuralNetwork> {
        None
    }

    fn evaluate(&self, input: ArrayView1<f32>) -> Array1<f32> {
        self.evaluate_inputs(input.insert_axis(Axis(0)))
            .flatten()
            .into_owned()
    }
    fn evaluate_inputs(&self, inputs: ArrayView2<f32>) -> Array2<f32>;

    /// Update weights and biases once based on a batch of input.
    fn train_batch(&mut self, inputs: ArrayView2<f32>, expected_output: ArrayView2<f32>);

    fn train(&mut self, data: &Dataset);

    fn error(&self, data: &Dataset) -> ModelError {
        let outputs = self.evaluate_inputs(data.test_data.view());

        let mean_square_error_sum = outputs
            .axis_iter(Axis(0))
            .zip(data.test_labels.axis_iter(Axis(0)))
            .map(|(output, expected)| math::mean_square_error(output, expected))
            .sum::<f32>();

        let correct_count = outputs
            .axis_iter(Axis(0))
            .zip(data.test_labels.axis_iter(Axis(0)))
            .filter(|(output, expected)| {
                let selected_digit = output
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .expect("Output has length >0")
                    .0;
                let expected_digit = expected
                    .iter()
                    .enumerate()
                    .find_map(|(digit, certainty)| (*certainty == 1.).then_some(digit))
                    .expect("One component in expected is 1.0");

                selected_digit == expected_digit
            })
            .count();

        ModelError {
            mean_square_error: mean_square_error_sum / data.test_len() as f32,
            accuracy: Percentage::from_ratio(correct_count as f32 / data.test_len() as f32),
        }
    }
}
