use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, Axis, linalg::Dot};
use rand::{
    SeedableRng,
    distr::{self, Distribution},
};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};

use crate::math;

/// A simple neural network
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuralNetwork {
    pub input_weights: Array2<f32>,
    pub input_biases: Array1<f32>,
    pub weights: Array3<f32>,
    pub biases: Array2<f32>,
    pub output_weights: Array2<f32>,
    pub output_biases: Array1<f32>,
}

impl NeuralNetwork {
    pub fn new_random(
        seed: u64,
        inputs: usize,
        outputs: usize,
        layer_nodes: usize,
        layers: usize,
    ) -> Self {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);

        let distr = distr::Uniform::new_inclusive(0.0, 1.0).expect("Range is valid");

        Self {
            input_weights: Array2::from_shape_fn((inputs, layer_nodes), |_| {
                distr.sample(&mut rng) / (layer_nodes * inputs) as f32
            }),
            // input_biases: Array1::from_shape_fn(layer_nodes, |_| distr.sample(&mut rng)),
            input_biases: Array1::from_shape_fn(layer_nodes, |_| 0.0),
            weights: Array3::from_shape_fn((layers, layer_nodes, layer_nodes), |_| {
                distr.sample(&mut rng) / (layer_nodes * layer_nodes) as f32
            }),
            // biases: Array2::from_shape_fn((layers, layer_nodes), |_| distr.sample(&mut rng)),
            biases: Array2::from_shape_fn((layers, layer_nodes), |_| 0.0),
            output_weights: Array2::from_shape_fn((layer_nodes, outputs), |_| {
                distr.sample(&mut rng) / (outputs * layer_nodes) as f32
            }),
            // output_biases: Array1::from_shape_fn(outputs, |_| distr.sample(&mut rng)),
            output_biases: Array1::from_shape_fn(outputs, |_| 0.0),
        }
    }

    /// Number of input nodes
    #[allow(unused)]
    pub fn inputs_len(&self) -> usize {
        self.input_biases.len_of(Axis(0))
    }

    /// Number of output nodes
    #[allow(unused)]
    pub fn outputs_len(&self) -> usize {
        self.output_biases.len_of(Axis(0))
    }

    /// Number of nodes per hidden layer
    pub fn layer_nodes_len(&self) -> usize {
        self.biases.len_of(Axis(1))
    }

    /// Number of hidden layers
    pub fn layers_len(&self) -> usize {
        self.biases.len_of(Axis(0))
    }

    #[allow(unused)]
    pub fn evaluate(&self, input: ArrayView1<f32>) -> Array1<f32> {
        let mut values = input.dot(&self.input_weights) + &self.input_biases;
        values.mapv_inplace(|value| math::sigmoid(value));

        for i in 0..self.layers_len() {
            let weights = self.weights.index_axis(Axis(0), i);
            let biases = self.biases.index_axis(Axis(0), i);

            values = values.dot(&weights) + biases;
            values.mapv_inplace(|value| math::sigmoid(value));
        }

        values = values.dot(&self.output_weights) + &self.output_biases;
        values.mapv_inplace(|value| math::sigmoid(value));

        values
    }

    /// Process multiple inputs at the same time, where the input vectors are stacked along axis 0,
    /// i.e. they are stacked as rows.
    pub fn evaluate_inputs(&self, inputs: ArrayView2<f32>) -> Array2<f32> {
        let mut values = inputs.dot(&self.input_weights) + &self.input_biases;
        values.mapv_inplace(|value| math::sigmoid(value));

        for i in 0..self.layers_len() {
            // println!("Propagating layer {}/{}", i, self.layers_len());
            let weights = self.weights.index_axis(Axis(0), i);
            let biases = self.biases.index_axis(Axis(0), i);

            values = values.dot(&weights) + biases;
            values.mapv_inplace(|value| math::sigmoid(value));
        }

        values = values.dot(&self.output_weights) + &self.output_biases;
        values.mapv_inplace(|value| math::sigmoid(value));

        values
    }

    /// Forward propagate input through the network, returning the output of each layer as a pair.
    /// This pair contains:
    /// 1. A matrix of the input of each layer after the first one.
    ///     The result matrix has the shape (n, m), where
    ///     ```text
    ///     n = self.layers_len() + 1
    ///     m = self.layer_nodes_len()
    ///     ```
    ///     The last vector contains the input values of the final output layer.
    /// 2. The output of the final layer as a vector of length `self.outputs_len()`.
    ///     This is equal to `self.evaluate(input)`.
    #[allow(unused)]
    pub fn evaluate_layers(&self, input: &ArrayView1<f32>) -> (Array2<f32>, Array1<f32>) {
        let mut layer_inputs = Array2::zeros((self.layers_len() + 1, self.layer_nodes_len()));
        let mut values = input.dot(&self.input_weights) + &self.input_biases;
        values.mapv_inplace(|value| math::sigmoid(value));

        for i in 0..self.layers_len() {
            layer_inputs.index_axis_mut(Axis(0), i).assign(&values);

            let weights = self.weights.index_axis(Axis(0), i);
            let biases = self.biases.index_axis(Axis(0), i);

            values = values.dot(&weights) + biases;
            values.mapv_inplace(|value| math::sigmoid(value));
        }

        layer_inputs
            .index_axis_mut(Axis(0), self.layers_len())
            .assign(&values);

        let mut output = values.dot(&self.output_weights) + &self.output_biases;
        output.mapv_inplace(|value| math::sigmoid(value));

        (layer_inputs, output)
    }

    /// Forward propagate many inputs through the network, returning the output of each layer as a
    /// pair.
    /// This pair contains:
    /// 1. A matrix of the input of each layer after the first one.
    ///     The result matrix has the shape (k, n, m), where
    ///     ```text
    ///     k = "number of inputs"
    ///     n = self.layers_len() + 1
    ///     m = self.layer_nodes_len()
    ///     ```
    ///     The last vector contains the input values of the final output layer.
    /// 2. The output of the final layer as a vector of length `self.outputs_len()`, enumerated in
    ///     a matrix along axis 0. Each row is equal to `self.evaluate(input)` for this row's
    ///     `input`.
    pub fn evaluate_inputs_layers(&self, inputs: &ArrayView2<f32>) -> (Array3<f32>, Array2<f32>) {
        let mut layer_inputs = Array3::zeros((
            inputs.len_of(Axis(0)),
            self.layers_len() + 1,
            self.layer_nodes_len(),
        ));
        let mut values = inputs.dot(&self.input_weights) + &self.input_biases;
        values.mapv_inplace(|value| math::sigmoid(value));

        for i in 0..self.layers_len() {
            layer_inputs.index_axis_mut(Axis(1), i).assign(&values);

            let weights = self.weights.index_axis(Axis(0), i);
            let biases = self.biases.index_axis(Axis(0), i);

            values = values.dot(&weights) + biases;
            values.mapv_inplace(|value| math::sigmoid(value));
        }

        layer_inputs
            .index_axis_mut(Axis(1), self.layers_len())
            .assign(&values);

        values = values.dot(&self.output_weights) + &self.output_biases;
        values.mapv_inplace(|value| math::sigmoid(value));

        (layer_inputs, values)
    }
}
