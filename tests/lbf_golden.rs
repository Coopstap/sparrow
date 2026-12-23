//! Golden test for the deterministic part of the optimizer: the LBF construction.
//!
//! The rest of the optimizer stops on wall-clock time, so runs never repeat exactly. LBF uses
//! only the seeded RNG, so a refactor that must not change behaviour has to leave its output
//! unchanged. Values are compared with a small tolerance because `sin`/`cos` may differ in the
//! last bit between platforms. Set `SPARROW_BLESS=1` to rewrite the golden files.

use jagua_rs::io::import::Importer;
use jagua_rs::probs::spp::io::import_instance;
use rand::SeedableRng;
use rand::rngs::Xoshiro256PlusPlus;
use sparrow::config::DEFAULT_SPARROW_CONFIG;
use sparrow::consts::LBF_SAMPLE_CONFIG;
use sparrow::optimizer::lbf::LBFBuilder;
use sparrow::util::io;
use std::path::Path;
use test_case::test_case;

const GOLDEN_DIR: &str = "tests/golden";
const TOLERANCE: f32 = 1e-3;

fn lbf_layout(name: &str) -> Vec<(usize, f32, f32, f32)> {
    let config = DEFAULT_SPARROW_CONFIG;
    let (ext_instance, _) =
        io::read_spp_input(Path::new(&format!("data/input/{name}.json"))).unwrap();
    let importer = Importer::new(
        config.cde_config,
        config.poly_simpl_tolerance,
        config.narrow_concavity_cutoff_ratio,
    );
    let instance = import_instance(&importer, &ext_instance).unwrap();
    let builder = LBFBuilder::new(
        instance,
        Xoshiro256PlusPlus::seed_from_u64(0),
        LBF_SAMPLE_CONFIG,
    )
    .and_then(LBFBuilder::construct)
    .unwrap();
    let mut layout = vec![(usize::MAX, builder.prob.strip_width(), 0.0, 0.0)];
    layout.extend(builder.prob.layout().placed_items().values().map(|pi| {
        let (x, y) = pi.d_transf().translation();
        (pi.item().idx(), pi.d_transf().rotation(), x, y)
    }));
    layout
}

fn to_text(layout: &[(usize, f32, f32, f32)]) -> String {
    layout
        .iter()
        .map(|(id, r, x, y)| format!("{id} {r:.6} {x:.6} {y:.6}\n"))
        .collect()
}

#[test_case("shirts"; "shirts")]
#[test_case("swim"; "swim")]
fn lbf_construction_is_unchanged(name: &str) {
    let layout = lbf_layout(name);
    let path = format!("{GOLDEN_DIR}/lbf_{name}_seed0.txt");
    if std::env::var_os("SPARROW_BLESS").is_some() || !Path::new(&path).exists() {
        std::fs::create_dir_all(GOLDEN_DIR).unwrap();
        std::fs::write(&path, to_text(&layout)).unwrap();
        eprintln!("[GOLDEN] wrote {path}");
        return;
    }
    let golden: Vec<(usize, f32, f32, f32)> = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|line| {
            let v: Vec<&str> = line.split_whitespace().collect();
            (
                v[0].parse().unwrap(),
                v[1].parse().unwrap(),
                v[2].parse().unwrap(),
                v[3].parse().unwrap(),
            )
        })
        .collect();
    assert_eq!(golden.len(), layout.len(), "number of placed items changed");
    for (i, (g, l)) in golden.iter().zip(&layout).enumerate() {
        assert_eq!(g.0, l.0, "item order changed at line {i}");
        for (a, b) in [(g.1, l.1), (g.2, l.2), (g.3, l.3)] {
            assert!(
                (a - b).abs() <= TOLERANCE * a.abs().max(1.0),
                "line {i}: {g:?} != {l:?}"
            );
        }
    }
}
