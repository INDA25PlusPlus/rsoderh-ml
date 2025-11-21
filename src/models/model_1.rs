use std::{fs, io::ErrorKind, time::Instant};

use anyhow::anyhow;
use ndarray::{
    Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis, linalg::Dot,
};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha12Rng;

use crate::{
    data::{self, Dataset},
    math,
    model::Model,
    neural_network::NeuralNetwork,
};

#[derive(Clone, Debug)]
pub struct SimpleModel {
    neural_network: NeuralNetwork,
    seed: u64,
    learning_rate: f32,
    training_iterations: usize,
    batch_size: usize,
    batch_count: usize,
}

impl Model for SimpleModel {
    fn default_seed() -> u64
    where
        Self: Sized,
    {
        1
    }
    fn model_id() -> u64
    where
        Self: Sized,
    {
        1
    }

    fn from_seed(seed: u64) -> Self {
        Self {
            neural_network: NeuralNetwork::new_random(
                seed,
                data::IMAGE_SIZE * data::IMAGE_SIZE,
                10,
                11,
                1,
            ),
            seed,
            learning_rate: 0.001,
            training_iterations: 100,
            batch_size: 100,
            batch_count: 100,
        }
    }

    fn load(&mut self) -> anyhow::Result<()> {
        let path = Self::serialization_path();
        let file = fs::File::open(path).map_err(|error| match error.kind() {
            ErrorKind::NotFound => anyhow!("Model has not been trained yet!"),
            _ => error.into(),
        })?;
        self.neural_network = serde_json::from_reader(file)?;

        Ok(())
    }

    fn save(&mut self) -> anyhow::Result<()> {
        let path = Self::serialization_path();
        let file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)?;
        serde_json::to_writer_pretty(file, &self.neural_network)?;

        println!("Saved model to '{}'", path.to_string_lossy());

        Ok(())
    }

    fn neural_network(&self) -> Option<&NeuralNetwork> {
        Some(&self.neural_network)
    }

    fn evaluate_inputs(&self, inputs: ArrayView2<f32>) -> Array2<f32> {
        self.neural_network.evaluate_inputs(inputs)
    }

    fn train_batch(&mut self, inputs: ArrayView2<f32>, expected_outputs: ArrayView2<f32>) {
        /// Stores the average gradient over a set of inputs.
        struct ParameterGradients {
            input_weight_gradient: Array2<f32>,
            input_bias_gradient: Array1<f32>,
            weight_gradients: Array3<f32>,
            bias_gradients: Array2<f32>,
            output_weight_gradient: Array2<f32>,
            output_bias_gradient: Array1<f32>,
        }
        // Computes the average error gradient of the neural networks parameters over a set of
        // input vectors (the input vectors are stored along axis 0).
        let gradients = {
            fn accumulate_layer_gradients(
                mut error_by_output_derivative: Array1<f32>,
                weights: &ArrayView2<f32>,
                input: &ArrayView1<f32>,
                activation_input: &ArrayView1<f32>,
                weight_gradients: &mut ArrayViewMut2<f32>,
                bias_gradients: &mut ArrayViewMut1<f32>,
            ) -> Array1<f32> {
                // d_error / d_out of this layer (before the activation layer)
                // Correct by 3b1b
                // error_by_output_derivative = error_by_output_derivative * activation_input
                //     .mapv(|value| math::sigmoid_derivative(value));
                // Correct by instructions
                error_by_output_derivative = error_by_output_derivative
                    .mapv_into(|derivative| math::sigmoid_derivative(derivative));

                // add d_error / d_weights
                weight_gradients.scaled_add(
                    1.,
                    &error_by_output_derivative
                        .view()
                        .insert_axis(Axis(1))
                        .dot(&input.insert_axis(Axis(0)))
                        // This step isn't mentioned by the instructions, but the dimensions don't
                        // match otherwise.
                        .reversed_axes(),
                );
                // add d_error / d_bias (apparently it's just d_error / d_out of the output layer)
                bias_gradients.scaled_add(1., &error_by_output_derivative);

                // d_error / d_out of the last hidden layer's activation function.
                weights
                    // .reversed_axes() // This should be necessary according to the instructions.
                    .dot(&error_by_output_derivative)
            }

            let mut input_weight_gradient =
                Array2::zeros(self.neural_network.input_weights.raw_dim());
            let mut input_bias_gradient = Array1::zeros(self.neural_network.input_biases.raw_dim());

            let mut weight_gradients = Array3::zeros(self.neural_network.weights.raw_dim());
            let mut bias_gradients = Array2::zeros(self.neural_network.biases.raw_dim());

            let mut output_weight_gradient =
                Array2::zeros(self.neural_network.output_weights.raw_dim());
            let mut output_bias_gradient =
                Array1::zeros(self.neural_network.output_biases.raw_dim());

            let (layer_inputs, outputs) = self.neural_network.evaluate_inputs_layers(&inputs);

            for (((input, layer_inputs), expected_output), output) in inputs
                .axis_iter(Axis(0))
                .zip(layer_inputs.axis_iter(Axis(0)))
                .zip(expected_outputs.axis_iter(Axis(0)))
                .zip(outputs.axis_iter(Axis(0)))
            {
                // d_error / d_out (out is the output for the current layer)
                let mut error_derivative =
                    math::mean_square_error_derivative(output.view(), expected_output);

                // Accumulate output layer gradient
                let layer_input =
                    layer_inputs.index_axis(Axis(0), layer_inputs.len_of(Axis(0)) - 1);
                error_derivative = accumulate_layer_gradients(
                    error_derivative,
                    &self.neural_network.output_weights.view(),
                    &layer_input,
                    &(layer_input.dot(&self.neural_network.output_weights)
                        + &self.neural_network.output_biases)
                        .view(),
                    &mut output_weight_gradient.view_mut(),
                    &mut output_bias_gradient.view_mut(),
                );

                // Accumulate hidden layer gradients
                for (
                    (((weights, biases), layer_input), mut weight_gradients),
                    mut bias_gradients,
                ) in self
                    .neural_network
                    .weights
                    .axis_iter(Axis(0))
                    .zip(self.neural_network.biases.axis_iter(Axis(0)))
                    // .zip(layer_inputs.axis_iter(Axis(0)).take(self.neural_network.layers_len()))
                    .zip(layer_inputs.axis_iter(Axis(0)))
                    .zip(weight_gradients.axis_iter_mut(Axis(0)))
                    .zip(bias_gradients.axis_iter_mut(Axis(0)))
                    .rev()
                {
                    error_derivative = accumulate_layer_gradients(
                        error_derivative,
                        &weights,
                        &layer_input,
                        &(layer_input.dot(&weights) + &biases).view(),
                        &mut weight_gradients,
                        &mut bias_gradients,
                    );
                }

                // Accumulate input layer gradient
                _ = accumulate_layer_gradients(
                    error_derivative,
                    &self.neural_network.input_weights.view(),
                    &input,
                    &(input.dot(&self.neural_network.input_weights)
                        + &self.neural_network.input_biases)
                        .view(),
                    &mut input_weight_gradient.view_mut(),
                    &mut input_bias_gradient.view_mut(),
                );
            }

            // Compute averages
            // let layer_count = (self.neural_network.layers_len() + 2) as f32;
            let input_count = (inputs.len_of(Axis(0))) as f32;
            input_weight_gradient /= input_count;
            input_bias_gradient /= input_count;
            weight_gradients /= input_count;
            bias_gradients /= input_count;
            output_weight_gradient /= input_count;
            output_bias_gradient /= input_count;

            ParameterGradients {
                input_weight_gradient,
                input_bias_gradient,
                weight_gradients,
                bias_gradients,
                output_weight_gradient,
                output_bias_gradient,
            }
        };

        self.neural_network
            .input_weights
            .scaled_add(-self.learning_rate, &gradients.input_weight_gradient);
        self.neural_network
            .input_biases
            .scaled_add(-self.learning_rate, &gradients.input_bias_gradient);
        self.neural_network
            .weights
            .scaled_add(-self.learning_rate, &gradients.weight_gradients);
        self.neural_network
            .biases
            .scaled_add(-self.learning_rate, &gradients.bias_gradients);
        self.neural_network
            .output_weights
            .scaled_add(-self.learning_rate, &gradients.output_weight_gradient);
        self.neural_network
            .output_biases
            .scaled_add(-self.learning_rate, &gradients.output_bias_gradient);
    }

    fn train(&mut self, data: &Dataset) {
        let mut rng = ChaCha12Rng::seed_from_u64(self.seed);
        rng.set_stream(1);

        let error = self.error(data);
        println!(
            "MSE: {}, accuracy: {}",
            error.mean_square_error, error.accuracy
        );

        for i in 0..self.training_iterations {
            let start = Instant::now();
            let mut concatenated_batch_indices = (0..data.train_len()).collect::<Box<[_]>>();
            concatenated_batch_indices.shuffle(&mut rng);

            let mut concatenated_batch_inputs = Array2::zeros(data.train_data.raw_dim());
            for index in concatenated_batch_indices.iter() {
                concatenated_batch_inputs
                    .index_axis_mut(Axis(0), *index)
                    .assign(&data.train_data.index_axis(Axis(0), *index));
            }
            let inputs_batches = concatenated_batch_inputs
                .axis_chunks_iter(Axis(0), self.batch_size)
                .take(self.batch_count);

            let mut concatenated_batch_labels = Array2::zeros(data.train_labels.raw_dim());
            for index in concatenated_batch_indices.iter() {
                concatenated_batch_labels
                    .index_axis_mut(Axis(0), *index)
                    .assign(&data.train_labels.index_axis(Axis(0), *index));
            }
            let labels_batches = concatenated_batch_labels
                .axis_chunks_iter(Axis(0), self.batch_size)
                .take(self.batch_count);

            println!("");

            // let batch_index =
            //     rng.random_range(0..(data.train_data.len_of(Axis(0)) - self.batch_size));
            // let batch_range = batch_index..(batch_index + self.batch_size);

            for (inputs, labels) in inputs_batches.zip(labels_batches) {
                self.train_batch(inputs, labels);
            }
            println!("Training epoch {}/{} done", i + 1, self.training_iterations);
            let error = self.error(data);
            println!(
                "MSE: {}, accuracy: {} (after {} s)",
                error.mean_square_error,
                error.accuracy,
                start.elapsed().as_secs_f64()
            );
        }
    }
}
