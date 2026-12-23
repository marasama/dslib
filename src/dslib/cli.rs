use crate::dslib::csv_parser::{read_csv, Column, CsvData};
use std::{env, fmt::Display, process::exit};

/// Hogwarts veri setinin sabit sütun düzeni.
pub const HOUSE_COL: usize = 1;
pub const FIRST_COURSE_COL: usize = 6;
pub const COURSE_COUNT: usize = 13;

/// Hatayı stderr'e yazar ve programı panic olmadan sonlandırır.
pub fn fail(message: impl Display) -> ! {
    eprintln!("Hata: {message}");
    exit(1);
}

/// Tam olarak `N` argüman bekler; aksi halde kullanım bilgisini basıp çıkar.
pub fn args<const N: usize>(usage: &str) -> [String; N] {
    let args: Vec<String> = env::args().skip(1).collect();
    args.try_into()
        .unwrap_or_else(|_| fail(format!("Kullanım: {usage}")))
}

pub fn load(path: &str) -> CsvData<f64> {
    let data = read_csv(path, true).unwrap_or_else(|e| fail(format!("{path} okunamadı: {e}")));
    if data.row_count == 0 {
        fail(format!("{path} içinde veri satırı yok"));
    }
    data
}

/// Grafik programları için: ev sütunu metin, 13 ders sütunu sayı olmalı.
pub fn load_hogwarts(path: &str) -> CsvData<f64> {
    let data = load(path);
    let courses = FIRST_COURSE_COL..FIRST_COURSE_COL + COURSE_COUNT;
    let valid = data.columns.len() >= courses.end
        && matches!(data.columns[HOUSE_COL], Column::Text(_))
        && data.columns[courses]
            .iter()
            .all(|c| matches!(c, Column::Number { .. }));
    if !valid {
        fail(format!("{path} beklenen Hogwarts veri seti düzeninde değil"));
    }
    data
}
