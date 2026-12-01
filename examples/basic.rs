use rust_emeans::{Config, Emeans};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let d = 4;
    let k = 8;
    let centers = [
        [-10.0_f32, -10.0, -10.0, -10.0],
        [-10.0, 10.0, 10.0, 10.0],
        [10.0, -10.0, 10.0, 10.0],
        [10.0, 10.0, -10.0, 10.0],
        [10.0, 10.0, 10.0, -10.0],
        [-10.0, -10.0, 10.0, 10.0],
        [-10.0, 10.0, -10.0, -10.0],
        [10.0, -10.0, -10.0, -10.0],
    ];
    let mut data = Vec::new();
    for i in 0..8_000 {
        let center = centers[i % centers.len()];
        for (j, &value) in center.iter().enumerate() {
            data.push(value + ((i * 17 + j * 31) % 9) as f32 * 0.02);
        }
    }

    let config = Config {
        nepochs: 2.0,
        seed: 1234,
        ..Config::default()
    };
    let mut model = Emeans::new(d, k, config)?;
    let result = model.train(&data)?;
    println!(
        "{} centroids, {} labels, {:.3} ms, {} splits",
        result.centroids.len() / d,
        result.labels.len(),
        result.elapsed.as_secs_f64() * 1e3,
        result.n_splits
    );
    Ok(())
}
