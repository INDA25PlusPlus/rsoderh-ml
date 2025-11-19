use rsoderh_ml::{data, model::Model, models::model_1};

fn main() {
    let data = data::load();
    let mut model = model_1::SimpleModel::new();
    println!("Training model...");
    model.train(&data);
    println!("Training finished");
    println!("{:?}", model);
}
