#[cfg(test)]
mod csv_tests {
    use crate::dslib::csv_parser::{self, Column};

    #[test]
    fn test_parse_dataset_test() {
        let data = csv_parser::read_csv::<f64>("dataset_test.csv", true).expect("Failed to read test dataset");
        assert_eq!(data.row_count, 400);
        assert_eq!(data.headers.len(), 19);
        assert_eq!(data.columns.len(), 19);

        // Hogwarts House is empty in test dataset, should be inferred as Text
        match &data.columns[1] {
            Column::Text(v) => {
                assert_eq!(v.len(), 400);
                assert!(v.iter().all(|s| s.is_empty()));
            }
            Column::Number { .. } => panic!("Hogwarts House in test dataset should be Text, not Number!"),
        }

        // Arithmancy is numerical
        match &data.columns[6] {
            Column::Number { rows: v, .. } => assert_eq!(v.len(), 400),
            Column::Text(_) => panic!("Arithmancy should be Number!"),
        }
    }

    #[test]
    fn test_parse_dataset_train() {
        let data = csv_parser::read_csv::<f64>("dataset_train.csv", true).expect("Failed to read train dataset");
        assert_eq!(data.row_count, 1600);
        assert_eq!(data.headers.len(), 19);
        assert_eq!(data.columns.len(), 19);

        // Hogwarts House is populated in train dataset
        match &data.columns[1] {
            Column::Text(v) => {
                assert_eq!(v.len(), 1600);
                assert_eq!(v[0], "Ravenclaw");
                assert_eq!(v[1], "Slytherin");
            }
            Column::Number { .. } => panic!("Hogwarts House in train dataset should be Text!"),
        }
    }

    #[test]
    fn test_quotes_and_escapes() {
        let csv_data = b"name,score,note\n\"Doe, John\",95.5,\"He said \"\"Hello\"\"\"\n\"Smith, Jane\",88.0,\"Normal note\"\n";
        let parsed = csv_parser::parse_csv::<f64>(csv_data, true).unwrap();
        assert_eq!(parsed.row_count, 2);
        assert_eq!(parsed.headers, vec!["name", "score", "note"]);

        match &parsed.columns[0] {
            Column::Text(v) => assert_eq!(v, &vec!["Doe, John", "Smith, Jane"]),
            _ => panic!("Expected text"),
        }
        match &parsed.columns[1] {
            Column::Number { rows: v, .. } => assert_eq!(v, &vec![95.5, 88.0]),
            _ => panic!("Expected number"),
        }
        match &parsed.columns[2] {
            Column::Text(v) => assert_eq!(v, &vec!["He said \"Hello\"", "Normal note"]),
            _ => panic!("Expected text"),
        }
    }

    #[test]
    fn test_blank_lines_are_skipped() {
        for csv in [&b"a,b\n1,2\n\n3,4\n\n"[..], &b"a,b\r\n1,2\r\n\r\n3,4\r\n\r\n"[..]] {
            let parsed = csv_parser::parse_csv::<f64>(csv, true).unwrap();
            assert_eq!(parsed.row_count, 2);
            match &parsed.columns[1] {
                Column::Number { rows, .. } => assert_eq!(rows, &vec![2.0, 4.0]),
                _ => panic!("Expected number"),
            }
        }
    }
}

#[cfg(test)]
mod logreg_tests {
    use crate::dslib::csv_parser::{parse_csv, read_csv};
    use crate::dslib::logreg::{number_column, text_column, Model, FEATURES, HOUSE_HEADER};

    /// 5 katlı çapraz doğrulama: model görmediği satırlarda en az %98 tutturmalı.
    #[test]
    fn test_cross_validation_accuracy() {
        let data = read_csv::<f64>("dataset_train.csv", true).unwrap();
        let labels = text_column(&data, HOUSE_HEADER).unwrap();
        let columns: Vec<&[f64]> = FEATURES
            .iter()
            .map(|f| number_column(&data, f).unwrap())
            .collect();

        let mut correct = 0;
        for fold in 0..5 {
            let pick = |held_out: bool| -> (Vec<Vec<f64>>, Vec<String>) {
                let keep = |i: &usize| (i % 5 == fold) == held_out;
                let rows: Vec<usize> = (0..labels.len()).filter(keep).collect();
                (
                    columns
                        .iter()
                        .map(|c| rows.iter().map(|&i| c[i]).collect())
                        .collect(),
                    rows.iter().map(|&i| labels[i].clone()).collect(),
                )
            };
            let (train_x, train_y) = pick(false);
            let (test_x, test_y) = pick(true);
            let train_x: Vec<&[f64]> = train_x.iter().map(Vec::as_slice).collect();
            let test_x: Vec<&[f64]> = test_x.iter().map(Vec::as_slice).collect();

            let (model, _) = Model::train(&train_x, &train_y).unwrap();
            let predicted = model.predict(&test_x);
            correct += predicted.iter().zip(&test_y).filter(|(p, y)| *p == y).count();
        }
        let accuracy = correct as f64 / labels.len() as f64;
        println!("cross-validation accuracy: {accuracy:.4}");
        assert!(accuracy >= 0.98, "accuracy = {accuracy}");
    }

    #[test]
    fn test_weights_round_trip() {
        let data = read_csv::<f64>("dataset_train.csv", true).unwrap();
        let labels = text_column(&data, HOUSE_HEADER).unwrap();
        let columns: Vec<&[f64]> = FEATURES
            .iter()
            .map(|f| number_column(&data, f).unwrap())
            .collect();
        let (model, _) = Model::train(&columns, labels).unwrap();
        let csv = model.to_csv();
        let loaded = Model::from_csv(&parse_csv(csv.as_bytes(), true).unwrap()).unwrap();
        assert_eq!(model, loaded);
    }
}
