use dslr::dslib::cli::{args, load_hogwarts};
use dslr::dslib::csv_parser::{Column, CsvData};
use eframe::egui;
use egui_plot::{Legend, Plot, PlotPoints, Points};

fn main() -> eframe::Result<()> {
    let [path] = args("scatter_plot dataset_train.csv");
    let columns = load_hogwarts(&path);
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default(),
        ..Default::default()
    };

    eframe::run_native(
        "Scatter Plot",
        native_options,
        Box::new(|_cc| Ok(Box::new(LogisticRegression::new(columns)))),
    )
}

#[allow(unused)]
struct LogisticRegression {
    data: CsvData<f64>,
    categories: Vec<String>,
    selected_class_idx_1: u8,
    prev_sel_idx_1: u8,
    selected_class_idx_2: u8,
    prev_sel_idx_2: u8,
    points: Vec<Vec<[f64; 2]>>,
}

fn classify(houses: &Column<f64>) -> Vec<String> {
    let mut categories: Vec<String> = Vec::new();

    match houses {
        Column::Text(v) => {
            for i in v.iter() {
                if !categories.contains(i) {
                    categories.push(i.clone());
                }
            }
        }
        Column::Number { .. } => {
            panic!("Wrong type of column to classify!");
        }
    }

    categories
}

impl LogisticRegression {
    pub fn new(data: CsvData<f64>) -> Self {
        let categories = classify(&data.columns[1]);
        println!("{:?}", categories);
        Self {
            data,
            categories,
            selected_class_idx_1: 7, // Astronomy
            prev_sel_idx_1: 0,
            selected_class_idx_2: 9, // Defense Against the Dark Arts
            prev_sel_idx_2: 0,
            points: Vec::new(),
        }
    }
}

fn class_color(ci: usize, alpha: u8) -> egui::Color32 {
    let hue = (ci as f32 * 0.618_034) % 1.0; // altın oran: komşu renkler birbirinden uzak kalır
    let [r, g, b] = eframe::epaint::Hsva::new(hue, 0.6, 0.8, 1.0).to_srgb();
    egui::Color32::from_rgba_unmultiplied(r, g, b, alpha)
}

fn draw_scatter_plot(
    data: &CsvData<f64>,
    idx_1: usize,
    idx_2: usize,
    categories: &[String],
) -> Vec<Vec<[f64; 2]>> {
    let classes = match &data.columns[1] {
        Column::Text(s) => s,
        Column::Number { .. } => panic!("Wrong data configuration!"),
    };

    let (col_1, col_2): (Vec<f64>, Vec<f64>) = match (&data.columns[idx_1], &data.columns[idx_2]) {
        (Column::Number { rows: rows_1, .. }, Column::Number { rows: rows_2, .. }) => {
            (rows_1.clone(), rows_2.clone())
        }

        (Column::Text(_), Column::Text(_)) => {
            panic!("Wrong data configuration!");
        }

        (Column::Number { .. }, Column::Text(_)) => {
            panic!("Wrong data configuration!");
        }

        (Column::Text { .. }, Column::Number { .. }) => {
            panic!("Wrong data configuration!");
        }
    };

    categories
        .iter()
        .map(|c| {
            col_1
                .iter()
                .zip(col_2.iter().zip(classes.iter()))
                .filter_map(|(a, (b, s))| if *s == *c && !a.is_nan() && !b.is_nan() { Some([*a, *b]) } else { None })
                .collect()
        })
        .collect()
}

impl eframe::App for LogisticRegression {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("hist")
            .resizable(true)
            .default_size(500.0)
            .show(ui, |ctx| {
                ctx.label("What are the two features that are similar?");
            });
        egui::Panel::left("settings")
            .resizable(false)
            .default_size(400.0)
            .show(ui, |ctx| {
                ctx.label("Scatter Plot");
                ctx.add_space(100.0);

                // Class seçimi
                let current_label_1 = &self.data.headers[self.selected_class_idx_1 as usize];
                egui::ComboBox::from_label("X axis")
                    .selected_text(current_label_1)
                    .show_ui(ctx, |ctx| {
                        for (idx, item) in self.data.headers.iter().enumerate().skip(6) {
                            ctx.selectable_value(&mut self.selected_class_idx_1, idx as u8, item);
                        }
                    });

                // Class seçimi
                let current_label_2 = &self.data.headers[self.selected_class_idx_2 as usize];
                egui::ComboBox::from_label("Y axis")
                    .selected_text(current_label_2)
                    .show_ui(ctx, |ctx| {
                        for (idx, item) in self.data.headers.iter().enumerate().skip(6) {
                            ctx.selectable_value(&mut self.selected_class_idx_2, idx as u8, item);
                        }
                    });
            });

        egui::CentralPanel::default().show(ui, |ctx| {
            let needs_reset = self.prev_sel_idx_1 != self.selected_class_idx_1
                || self.prev_sel_idx_2 != self.selected_class_idx_2;
            if needs_reset {
                self.points = draw_scatter_plot(
                    &self.data,
                    self.selected_class_idx_1 as usize,
                    self.selected_class_idx_2 as usize,
                    &self.categories,
                );
                self.prev_sel_idx_1 = self.selected_class_idx_1;
                self.prev_sel_idx_2 = self.selected_class_idx_2;
            }
            Plot::new("scatter_plot")
                .legend(Legend::default())
                .x_axis_label(&self.data.headers[self.selected_class_idx_1 as usize])
                .y_axis_label(&self.data.headers[self.selected_class_idx_2 as usize])
                .show(ctx, |plot_ui| {
                    if needs_reset {
                        plot_ui.set_auto_bounds(egui::Vec2b::TRUE);
                    }
                    for (idx, v) in self.points.iter().enumerate() {
                        let points: PlotPoints = v.clone().into();
                        plot_ui.points(
                            Points::new(self.categories[idx].clone(), points)
                                .radius(3.0)
                                .color(class_color(idx, 255)),
                        );
                    }
                });
        });
    }
}
