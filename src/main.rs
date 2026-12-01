use rust_emeans::{BatchLaw, Config, Emeans, Revival};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug)]
struct Args {
    input: PathBuf,
    rows: usize,
    dim: usize,
    clusters: usize,
    output_prefix: Option<PathBuf>,
    init: Option<PathBuf>,
    config: Config,
    threads: usize,
}

impl Args {
    fn parse() -> std::result::Result<Self, String> {
        let mut input = None;
        let mut rows = None;
        let mut dim = None;
        let mut clusters = None;
        let mut output_prefix = None;
        let mut init = None;
        let mut config = Config::default();
        let mut threads = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1);
        let mut values = std::env::args().skip(1);
        while let Some(arg) = values.next() {
            let mut value = || {
                values
                    .next()
                    .ok_or_else(|| format!("missing value after {arg}"))
            };
            match arg.as_str() {
                "--input" => input = Some(PathBuf::from(value()?)),
                "--rows" => rows = Some(parse_usize(&value()?, "--rows")?),
                "--dim" => dim = Some(parse_usize(&value()?, "--dim")?),
                "--clusters" => clusters = Some(parse_usize(&value()?, "--clusters")?),
                "--epochs" => {
                    config.nepochs = value()?
                        .parse()
                        .map_err(|_| "--epochs must be a number".to_string())?
                }
                "--batch-size" => {
                    config.batch_size = Some(parse_usize(&value()?, "--batch-size")?)
                }
                "--alpha0" => {
                    config.alpha0 = Some(
                        value()?
                            .parse()
                            .map_err(|_| "--alpha0 must be a number".to_string())?,
                    )
                }
                "--seed" => {
                    config.seed = value()?
                        .parse()
                        .map_err(|_| "--seed must be an integer".to_string())?
                }
                "--batch-law" => {
                    config.batch_law = match value()?.as_str() {
                        "auto" => BatchLaw::Auto,
                        "quality" => BatchLaw::Quality,
                        "throughput" => BatchLaw::Throughput,
                        _ => return Err("--batch-law must be auto, quality or throughput".into()),
                    }
                }
                "--revival" => {
                    let raw = value()?;
                    config.revival = match raw.as_str() {
                        "auto" => Revival::Auto,
                        "off" | "none" => Revival::Disabled,
                        _ if raw.starts_with("mass:") => Revival::Mass(
                            raw[5..]
                                .parse()
                                .map_err(|_| "--revival mass needs a numeric fraction".to_string())?,
                        ),
                        _ => return Err("--revival must be auto, off or mass:<fraction>".into()),
                    }
                }
                "--max-points-per-centroid" => {
                    config.max_points_per_centroid =
                        Some(parse_usize(&value()?, "--max-points-per-centroid")?)
                }
                "--spherical" => config.spherical = true,
                "--no-capture" => config.capture_assignments = false,
                "--no-handover" => config.closing_handover = false,
                "--threads" => threads = parse_usize(&value()?, "--threads")?,
                "--init" => init = Some(PathBuf::from(value()?)),
                "--output-prefix" => output_prefix = Some(PathBuf::from(value()?)),
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                _ => return Err(format!("unknown argument: {arg}")),
            }
        }
        Ok(Self {
            input: input.ok_or("--input is required")?,
            rows: rows.ok_or("--rows is required")?,
            dim: dim.ok_or("--dim is required")?,
            clusters: clusters.ok_or("--clusters is required")?,
            output_prefix,
            init,
            config,
            threads,
        })
    }
}

fn parse_usize(text: &str, flag: &str) -> std::result::Result<usize, String> {
    text.parse()
        .map_err(|_| format!("{flag} must be a non-negative integer"))
}

fn print_help() {
    println!(
        "\
rust-emeans CLI

Required:
  --input FILE       little-endian row-major f32 matrix
  --rows N           matrix rows
  --dim D            vector dimension
  --clusters K       number of centroids

Training:
  --epochs F         passes over data (default 5)
  --batch-law LAW    auto | quality | throughput
  --batch-size N     manual batch size
  --alpha0 F         manual initial EMA step
  --seed N           reproducible seed (default 1234)
  --revival MODE     auto | off | mass:<fraction>
  --spherical        cosine clustering; normalize input rows first
  --max-points-per-centroid N
  --no-handover      disable last-pass split repair
  --no-capture       do not retain last-pass labels

Runtime/output:
  --threads N
  --init FILE        optional starting centroids, k*d f32 values
  --output-prefix P  writes P.centroids.f32 and P.labels.i32
"
    );
}

fn read_f32(path: &PathBuf) -> io::Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "f32 file length must be divisible by 4",
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn write_f32(path: &PathBuf, values: &[f32]) -> io::Result<()> {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    fs::write(path, bytes)
}

fn write_i32(path: &PathBuf, values: &[i32]) -> io::Result<()> {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    fs::write(path, bytes)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}

fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse().map_err(|message| {
        io::Error::new(io::ErrorKind::InvalidInput, format!("{message}\n\nuse --help"))
    })?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;

    let read_start = Instant::now();
    let x = read_f32(&args.input)?;
    if x.len() != args.rows.saturating_mul(args.dim) {
        return Err(format!(
            "input has {} values, expected rows*dim={}",
            x.len(),
            args.rows.saturating_mul(args.dim)
        )
        .into());
    }
    let init = args.init.as_ref().map(read_f32).transpose()?;
    let io_elapsed = read_start.elapsed();

    let mut model = Emeans::new(args.dim, args.clusters, args.config)?;
    let train_start = Instant::now();
    let result = model.train_with_centroids(&x, init.as_deref())?;
    let train_elapsed = train_start.elapsed();

    if let Some(prefix) = &args.output_prefix {
        let mut centroid_path = prefix.clone().into_os_string();
        centroid_path.push(".centroids.f32");
        write_f32(&PathBuf::from(centroid_path), &result.centroids)?;
        if !result.labels.is_empty() {
            let mut label_path = prefix.clone().into_os_string();
            label_path.push(".labels.i32");
            write_i32(&PathBuf::from(label_path), &result.labels)?;
        }
    }

    println!("{{");
    println!("  \"algorithm\": \"e-means-rust\",");
    println!("  \"n\": {},", result.recipe.n);
    println!("  \"d\": {},", args.dim);
    println!("  \"k\": {},", args.clusters);
    println!("  \"epochs\": {},", result.recipe.nepochs);
    println!("  \"batch_size\": {},", result.recipe.batch_size);
    println!(
        "  \"alpha0\": {:.9},",
        result.recipe.alpha0
    );
    println!("  \"total_steps\": {},", result.recipe.total_steps);
    println!("  \"n_splits\": {},", result.n_splits);
    println!("  \"handover_second_nearest\": {},", result.handover_second_nearest);
    println!("  \"handover_searched\": {},", result.handover_searched);
    println!("  \"io_seconds\": {:.6},", io_elapsed.as_secs_f64());
    println!("  \"train_seconds\": {:.6},", train_elapsed.as_secs_f64());
    println!("  \"elapsed_seconds\": {:.6},", result.elapsed.as_secs_f64());
    println!(
        "  \"objective_history\": [{}]",
        result
            .objective_history
            .iter()
            .map(|value| format!("{value:.9}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("}}");
    Ok(())
}
