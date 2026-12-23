use dslr::dslib::cli::{args, fail, load};
use dslr::dslib::logreg::{number_column, text_column, Model, FEATURES, HOUSE_HEADER};
use std::fs;

const WEIGHTS_FILE: &str = "weights.csv";

fn main() {
    let [path] = args("logreg_train dataset_train.csv");
    let data = load(&path);

    let labels = text_column(&data, HOUSE_HEADER).unwrap_or_else(|e| fail(e));
    let columns: Vec<&[f64]> = FEATURES
        .iter()
        .map(|f| number_column(&data, f).unwrap_or_else(|e| fail(e)))
        .collect();

    let (model, costs) = Model::train(&columns, labels).unwrap_or_else(|e| fail(e));
    for (house, cost) in model.houses.iter().zip(costs) {
        println!("{house:<12} cost = {cost:.6}");
    }

    let correct = model
        .predict(&columns)
        .iter()
        .zip(labels)
        .filter(|(p, l)| **p == l.as_str())
        .count();
    println!(
        "Eğitim accuracy: {:.2}%",
        100.0 * correct as f64 / labels.len() as f64
    );

    fs::write(WEIGHTS_FILE, model.to_csv())
        .unwrap_or_else(|e| fail(format!("{WEIGHTS_FILE} yazılamadı: {e}")));
    println!("Ağırlıklar {WEIGHTS_FILE} dosyasına yazıldı.");
}
