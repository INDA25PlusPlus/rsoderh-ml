use mnist::{Mnist, MnistBuilder};
use ndarray::{Array2, Axis};

pub static TRAINING_SET_LENGTH: usize = 50_000;
pub static VALIDATION_SET_LENGTH: usize = 10_000;
pub static TEST_SET_LENGTH: usize = 10_000;
/// Width of input images in pixels.
pub static IMAGE_SIZE: usize = 28;

pub struct Dataset {
    pub train_data: Array2<f32>,
    pub train_labels: Array2<f32>,
    pub validation_data: Array2<f32>,
    pub validation_labels: Array2<f32>,
    pub test_data: Array2<f32>,
    pub test_labels: Array2<f32>,
}

impl Dataset {
    pub fn train_len(&self) -> usize {
        self.train_data.len_of(Axis(0))
    }
    pub fn validation_len(&self) -> usize {
        self.validation_data.len_of(Axis(0))
    }
    pub fn test_len(&self) -> usize {
        self.test_data.len_of(Axis(0))
    }
}

pub fn load() -> Dataset {
    let Mnist {
        trn_img,
        trn_lbl,
        val_img,
        val_lbl,
        tst_img,
        tst_lbl,
    } = MnistBuilder::new()
        .base_path("assets/mnist")
        .label_format_one_hot()
        .training_set_length(TRAINING_SET_LENGTH as u32)
        .validation_set_length(VALIDATION_SET_LENGTH as u32)
        .test_set_length(TEST_SET_LENGTH as u32)
        .finalize();

    let train_data =
        Array2::from_shape_vec((TRAINING_SET_LENGTH, IMAGE_SIZE * IMAGE_SIZE), trn_img)
            .expect("Dataset images have the specified dimensions")
            .map(|x| *x as f32 / 256.);

    let train_labels = Array2::from_shape_vec((TRAINING_SET_LENGTH, 10), trn_lbl)
        .expect("Error converting training labels to Array2 struct")
        .map(|x| *x as f32);

    let validation_data =
        Array2::from_shape_vec((VALIDATION_SET_LENGTH, IMAGE_SIZE * IMAGE_SIZE), val_img)
            .expect("Error converting images to Array3 struct")
            .map(|x| *x as f32 / 256.);

    let validation_labels = Array2::from_shape_vec((VALIDATION_SET_LENGTH, 10), val_lbl)
        .expect("Error converting testing labels to Array2 struct")
        .map(|x| *x as f32);

    let test_data = Array2::from_shape_vec((TEST_SET_LENGTH, IMAGE_SIZE * IMAGE_SIZE), tst_img)
        .expect("Error converting images to Array3 struct")
        .map(|x| *x as f32 / 256.);

    let test_labels = Array2::from_shape_vec((TEST_SET_LENGTH, 10), tst_lbl)
        .expect("Error converting testing labels to Array2 struct")
        .map(|x| *x as f32);

    Dataset {
        train_data,
        train_labels,
        validation_data,
        validation_labels,
        test_data,
        test_labels,
    }
}
