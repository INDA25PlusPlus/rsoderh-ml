use std::io::{self, Write};

use clap::Parser as ClapParser;
use crossterm::{
    QueueableCommand, cursor,
    style::{self, Stylize},
};
use ndarray::Axis;

use crate::{data, model::Model, models};

#[derive(ClapParser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    /// The model version to use as an integer (from 1 to 1). If not given you're prompted after
    /// starting.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=1))]
    model: Option<u8>,
    /// Train the selected model and save the parameters to the designated location.
    #[arg(long)]
    train: bool,
    /// Initialize the selected model with random parameters and save them to the designated
    /// location.
    #[arg(long)]
    save_no_training: bool,
}

#[derive(Copy, Clone)]
enum Command {
    Playground,
    Train,
    SaveNoTraining,
}

impl Command {
    pub fn verb(&self) -> &'static str {
        match self {
            Command::Playground => "start playground with",
            Command::Train => "train",
            Command::SaveNoTraining => "initialize with random parameters",
        }
    }
}

pub fn playground(mut model: Box<dyn Model>) -> anyhow::Result<()> {
    model.load()?;

    let data = data::load();

    loop {
        let index = inquire::CustomType::<usize>::new("Select image from data set (0..50_000)")
            .with_parser(&|string| {
                string
                    .parse()
                    .map_err(|_| ())
                    .and_then(|value| (value < 50_000).then_some(value).ok_or(()))
            })
            .with_error_message("Please type an integer between 0 and 50_000 (exclusive)")
            .prompt()?;

        let input = data.test_data.index_axis(Axis(0), index);
        let input_image = input
            .to_shape((data::IMAGE_SIZE, data::IMAGE_SIZE))
            .expect("It haz the correct shape");

        for y in 0..data::IMAGE_SIZE {
            for x in 0..data::IMAGE_SIZE {
                let value = input_image[(y, x)];
                let value_u8 = (value * 255.) as u8;
                let color = style::Color::Rgb {
                    r: value_u8,
                    g: value_u8,
                    b: value_u8,
                };

                print!("{}", "██".with(color));
            }
            print!("\n");
        }

        let expected = data.test_labels.index_axis(Axis(0), index);
        let expected_digit = expected
            .iter()
            .enumerate()
            .find_map(|(digit, certainty)| (*certainty == 1.).then_some(digit))
            .expect("One component is 1.0");

        let mut stdout = io::stdout();

        stdout
            .queue(cursor::SavePosition)?
            .queue(cursor::MoveUp(data::IMAGE_SIZE as u16))?
            .queue(cursor::MoveRight(data::IMAGE_SIZE as u16 * 2 + 1))?;
        let (column, row) = cursor::position()?;
        stdout
            .queue(style::PrintStyledContent(format!("Image {}", index).bold()))?
            .queue(cursor::MoveTo(column, row + 1))?
            .queue(style::Print(format!("Digit: {}", expected_digit)))?;

        if let Some(neural_network) = model.neural_network() {
            let (layour_outputs, output) = neural_network.evaluate_layers(&input.view());
            let guessed_digit = output
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .expect("Output has length >0")
                .0;

            stdout
                .queue(cursor::MoveTo(column, row + 3))?
                .queue(style::PrintStyledContent("Neural network".bold()))?
                .queue(style::Print(format!(" (guessed {})", guessed_digit)))?
                .queue(cursor::MoveTo(column + 3, row + 4))?
                .queue(style::PrintStyledContent("in".dim()))?
                .queue(cursor::MoveTo(
                    column + 3 + 2 + 6 * (neural_network.layers_len() as u16 + 2),
                    row + 4,
                ))?
                .queue(style::PrintStyledContent("out".dim()))?;

            for i in 0..=9 {
                stdout
                    .queue(cursor::MoveTo(column, row + 5 + i))?
                    .queue(style::Print(format!("{}: ", i)))?
                    // .queue(style::PrintStyledContent(
                    //     format!("{:.3}", input[i as usize]).italic(),
                    // ))?
                    .queue(cursor::MoveTo(
                        column + 3 + 6 * (neural_network.layers_len() as u16 + 2),
                        row + 5 + i,
                    ))?
                    .queue(style::PrintStyledContent(
                        format!("{:.3}", output[i as usize]).italic().green(),
                    ))?;
            }

            for i in 0..(neural_network.layer_nodes_len()) {
                stdout.queue(cursor::MoveTo(column + 8, row + 5 + i as u16))?;
                for layer in 0..(neural_network.layers_len() + 1) {
                    stdout.queue(style::PrintStyledContent(
                        format!(" {:.3}", layour_outputs[(layer, i)]).italic(),
                    ))?;
                }
            }
        } else {
            let output = model.evaluate(input.view());
            let guessed_digit = output
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .expect("Output has length >0")
                .0;

            stdout
                .queue(cursor::MoveTo(column, row + 3))?
                .queue(style::PrintStyledContent("Probabilities".bold()))?
                .queue(style::Print(format!(" (guessed {})", guessed_digit)))?;

            for i in 0..=9 {
                stdout
                    .queue(cursor::MoveTo(column, row + 4 + i))?
                    .queue(style::Print(format!("{}: ", i)))?
                    .queue(style::PrintStyledContent(
                        format!("{:.3}", output[i as usize]).italic(),
                    ))?;
            }
        }
        stdout.queue(cursor::RestorePosition)?.flush()?;

        println!()
    }
}

pub fn train(mut model: Box<dyn Model>) -> anyhow::Result<()> {
    let data = data::load();
    model.train(&data);
    model.save()
}

pub fn save_no_training(mut model: Box<dyn Model>) -> anyhow::Result<()> {
    model.save()
}

pub fn start() -> anyhow::Result<()> {
    let args = Args::parse();

    let command = if args.train {
        Command::Train
    } else if args.save_no_training {
        Command::SaveNoTraining
    } else {
        Command::Playground
    };

    let model = match args.model {
        Some(model) => model,
        None => inquire::Select::new(&format!("Select model to {}", command.verb()), vec![1])
            .prompt()?,
    };

    let model: Box<dyn Model> = match model {
        1 => Box::new(models::model_1::SimpleModel::new()),
        _ => panic!("Surely I won't forget to keep the allowed IDs in sync"),
    };

    match command {
        Command::Playground => playground(model),
        Command::Train => train(model),
        Command::SaveNoTraining => save_no_training(model),
    }?;

    Ok(())
}
