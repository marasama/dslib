use dslr::dslib::cli::{args, fail, load};
use dslr::dslib::logreg::{number_column, Model};
use std::fs;

const OUTPUT_FILE: &str = "houses.csv";

fn main() {
    let [data_path, weights_path] = args("logreg_predict dataset_test.csv weights.csv");
    let data = load(&data_path);
    let model = Model::from_csv(&load(&weights_path))
        .unwrap_or_else(|e| fail(format!("{weights_path}: {e}")));

    let index = number_column(&data, "Index").unwrap_or_else(|e| fail(e));
    let columns: Vec<&[f64]> = model
        .features
        .iter()
        .map(|f| number_column(&data, f).unwrap_or_else(|e| fail(e)))
        .collect();

    let mut out = String::from("Index,Hogwarts House\n");
    for (i, house) in index.iter().zip(model.predict(&columns)) {
        out.push_str(&format!("{i},{house}\n"));
    }
    fs::write(OUTPUT_FILE, out)
        .unwrap_or_else(|e| fail(format!("{OUTPUT_FILE} yazılamadı: {e}")));
    println!("{} tahmin {OUTPUT_FILE} dosyasına yazıldı.", index.len());
}
