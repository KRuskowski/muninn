//! Writes the starting corpus of every target: `seeds <corpus dir>`
//! creates `<corpus dir>/<target>/seed-<n>` files.

fn main() {
  let root = std::env::args()
    .nth(1)
    .unwrap_or_else(|| "corpus".to_string());
  for (target, seeds) in muninn_fuzz::seeds::all() {
    let dir = std::path::Path::new(&root).join(target);
    std::fs::create_dir_all(&dir).unwrap();
    for (i, s) in seeds.iter().enumerate() {
      std::fs::write(dir.join(format!("seed-{i:03}")), s).unwrap();
    }
    println!("{target}: {} seeds", seeds.len());
  }
}
