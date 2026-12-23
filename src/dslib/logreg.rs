use crate::dslib::csv_parser::{Column, CsvData};

/// Eğitimde kullanılan dersler. Pair plot'a göre elenenler:
/// - Arithmancy, Care of Magical Creatures: dört evde de aynı dağılıyor, ayırt edici değil.
/// - Defense Against the Dark Arts: Astronomy ile birebir (negatif) korelasyonlu, ek bilgi taşımıyor.
pub const FEATURES: [&str; 10] = [
    "Astronomy",
    "Herbology",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Charms",
    "Flying",
];

pub const HOUSE_HEADER: &str = "Hogwarts House";
const BIAS: &str = "Bias";
const LEARNING_RATE: f64 = 0.5;
const ITERATIONS: usize = 1000;

/// One-vs-all model: her ev için ayrı bir ağırlık vektörü (ilk eleman bias).
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub features: Vec<String>,
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
    pub houses: Vec<String>,
    pub weights: Vec<Vec<f64>>,
}

pub fn column<'a>(data: &'a CsvData<f64>, name: &str) -> Result<&'a Column<f64>, String> {
    data.headers
        .iter()
        .position(|h| h == name)
        .map(|i| &data.columns[i])
        .ok_or_else(|| format!("'{name}' sütunu bulunamadı"))
}

pub fn text_column<'a>(data: &'a CsvData<f64>, name: &str) -> Result<&'a [String], String> {
    match column(data, name)? {
        Column::Text(rows) => Ok(rows),
        Column::Number { .. } => Err(format!("'{name}' sütunu metin olmalı")),
    }
}

pub fn number_column<'a>(data: &'a CsvData<f64>, name: &str) -> Result<&'a [f64], String> {
    match column(data, name)? {
        Column::Number { rows, .. } => Ok(rows),
        Column::Text(_) => Err(format!("'{name}' sütunu sayısal olmalı")),
    }
}

/// g(z) = 1 / (1 + e^-z)
fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// J(θ) = -1/m Σ [ y log(h) + (1 - y) log(1 - h) ]
fn cost(rows: &[Vec<f64>], targets: &[f64], theta: &[f64]) -> f64 {
    const EPS: f64 = 1e-15; // log(0) koruması
    let total: f64 = rows
        .iter()
        .zip(targets)
        .map(|(x, y)| {
            let h = sigmoid(dot(theta, x)).clamp(EPS, 1.0 - EPS);
            y * h.ln() + (1.0 - y) * (1.0 - h).ln()
        })
        .sum();
    -total / rows.len() as f64
}

/// Batch gradient descent: ∂J/∂θj = 1/m Σ (h(x) - y) xj
fn gradient_descent(rows: &[Vec<f64>], targets: &[f64]) -> Vec<f64> {
    let mut theta = vec![0.0; rows[0].len()];
    let step = LEARNING_RATE / rows.len() as f64;
    for _ in 0..ITERATIONS {
        let mut gradient = vec![0.0; theta.len()];
        for (x, y) in rows.iter().zip(targets) {
            let error = sigmoid(dot(&theta, x)) - y;
            for (g, xj) in gradient.iter_mut().zip(x) {
                *g += error * xj;
            }
        }
        for (t, g) in theta.iter_mut().zip(&gradient) {
            *t -= step * g;
        }
    }
    theta
}

fn mean_std(values: &[f64]) -> (f64, f64) {
    let known: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
    if known.is_empty() {
        return (0.0, 1.0);
    }
    let n = known.len() as f64;
    let mean = known.iter().sum::<f64>() / n;
    let std = (known.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    (mean, if std > 0.0 { std } else { 1.0 })
}

/// Standartlaştırılmış satırlar; başa bias için 1 eklenir.
/// Eksik not, eğitim ortalaması kabul edilir (standart değeri 0).
fn design_matrix(columns: &[&[f64]], means: &[f64], stds: &[f64]) -> Vec<Vec<f64>> {
    let row_count = columns.first().map_or(0, |c| c.len());
    (0..row_count)
        .map(|r| {
            let mut row = Vec::with_capacity(columns.len() + 1);
            row.push(1.0);
            for ((col, mean), std) in columns.iter().zip(means).zip(stds) {
                let v = col[r];
                row.push(if v.is_nan() { 0.0 } else { (v - mean) / std });
            }
            row
        })
        .collect()
}

impl Model {
    /// Modeli eğitir; ikinci değer her evin son maliyetidir (cost).
    pub fn train(columns: &[&[f64]], labels: &[String]) -> Result<(Self, Vec<f64>), String> {
        let mut houses: Vec<String> = Vec::new();
        for label in labels {
            if label.is_empty() {
                return Err("eğitim verisinde evi boş olan satır var".into());
            }
            if !houses.contains(label) {
                houses.push(label.clone());
            }
        }
        if houses.len() < 2 {
            return Err("eğitim için en az iki farklı ev gerekli".into());
        }
        houses.sort();

        let (means, stds): (Vec<f64>, Vec<f64>) = columns.iter().map(|c| mean_std(c)).unzip();
        let rows = design_matrix(columns, &means, &stds);

        let mut weights = Vec::with_capacity(houses.len());
        let mut costs = Vec::with_capacity(houses.len());
        for house in &houses {
            let targets: Vec<f64> = labels
                .iter()
                .map(|l| if l == house { 1.0 } else { 0.0 })
                .collect();
            let theta = gradient_descent(&rows, &targets);
            costs.push(cost(&rows, &targets, &theta));
            weights.push(theta);
        }

        let features = FEATURES.iter().map(|f| f.to_string()).collect();
        Ok((
            Self {
                features,
                means,
                stds,
                houses,
                weights,
            },
            costs,
        ))
    }

    /// Her satır için olasılığı en yüksek olan evi seçer.
    pub fn predict(&self, columns: &[&[f64]]) -> Vec<&str> {
        design_matrix(columns, &self.means, &self.stds)
            .iter()
            .map(|x| {
                let mut best = 0;
                let mut best_p = f64::NEG_INFINITY;
                for (i, theta) in self.weights.iter().enumerate() {
                    let p = sigmoid(dot(theta, x));
                    if p > best_p {
                        best = i;
                        best_p = p;
                    }
                }
                self.houses[best].as_str()
            })
            .collect()
    }

    /// Ağırlık dosyası: her satır bir feature, her ev bir sütun.
    pub fn to_csv(&self) -> String {
        let mut out = format!("Feature,Mean,Std,{}\n", self.houses.join(","));
        for j in 0..=self.features.len() {
            let (name, mean, std) = if j == 0 {
                (BIAS, 0.0, 1.0)
            } else {
                (self.features[j - 1].as_str(), self.means[j - 1], self.stds[j - 1])
            };
            out.push_str(&format!("{name},{mean},{std}"));
            for theta in &self.weights {
                out.push_str(&format!(",{}", theta[j]));
            }
            out.push('\n');
        }
        out
    }

    pub fn from_csv(data: &CsvData<f64>) -> Result<Self, String> {
        let names = text_column(data, "Feature")?;
        let means = number_column(data, "Mean")?;
        let stds = number_column(data, "Std")?;
        if data.headers.len() < 5 || names.len() < 2 || names[0] != BIAS {
            return Err("geçersiz ağırlık dosyası".into());
        }
        let houses = data.headers[3..].to_vec();
        let weights = houses
            .iter()
            .map(|h| number_column(data, h).map(<[f64]>::to_vec))
            .collect::<Result<Vec<_>, _>>()?;
        if !weights.iter().flatten().chain(means).chain(stds).all(|v| v.is_finite()) {
            return Err("ağırlık dosyasında eksik veya geçersiz değer var".into());
        }
        Ok(Self {
            features: names[1..].to_vec(),
            means: means[1..].to_vec(),
            stds: stds[1..].to_vec(),
            houses,
            weights,
        })
    }
}
