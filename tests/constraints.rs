//! Placement constraints: fixed items stay put, edge-line items stay on their line, and the
//! optimizer still reaches a feasible solution. Runs are short; debug assertions stay on.

use jagua_rs::geometry::DTransformation;
use jagua_rs::geometry::geo_traits::Transformable;
use jagua_rs::geometry::primitives::Rect;
use jagua_rs::io::ext_repr::{
    ExtItem as BaseItem, ExtOrientation, ExtRotation, ExtSPolygon, ExtShape,
};
use jagua_rs::io::import::Importer;
use jagua_rs::probs::spp::entities::{SPInstance, SPProblem, SPSolution};
use jagua_rs::probs::spp::io::ext_repr::{ExtItem, ExtSPInstance};
use jagua_rs::probs::spp::io::import_instance;
use rand::SeedableRng;
use rand::rngs::Xoshiro256PlusPlus;
use sparrow::config::{DEFAULT_SPARROW_CONFIG, SparrowConfig};
use sparrow::constraints::{Constraints, PlacementConstraint, Side, rotation_gap};
use sparrow::optimizer::optimize_constrained;
use sparrow::quantify::tracker::CollisionTracker;
use sparrow::util::io;
use sparrow::util::listener::DummySolListener;
use sparrow::util::terminator::BasicTerminator;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use test_case::test_case;

const SECONDS: f32 = 4.0;

fn config() -> SparrowConfig {
    let mut config = DEFAULT_SPARROW_CONFIG;
    config.expl_cfg.time_limit = Duration::from_secs_f32(SECONDS * 0.8);
    config.cmpr_cfg.time_limit = Duration::from_secs_f32(SECONDS * 0.2);
    config.expl_cfg.separator_config.n_workers = 2;
    config.cmpr_cfg.separator_config.n_workers = 2;
    config
}

fn import(ext: &ExtSPInstance, config: &SparrowConfig) -> SPInstance {
    let importer = Importer::new(
        config.cde_config,
        config.poly_simpl_tolerance,
        config.narrow_concavity_cutoff_ratio,
    );
    import_instance(&importer, ext).unwrap()
}

fn solve(
    instance: &SPInstance,
    constraints: &Arc<Constraints>,
    config: &SparrowConfig,
) -> SPSolution {
    optimize_constrained(
        instance.clone(),
        constraints.clone(),
        Xoshiro256PlusPlus::seed_from_u64(0),
        &mut DummySolListener,
        &mut BasicTerminator::new(),
        &config.expl_cfg,
        &config.cmpr_cfg,
        None,
    )
    .unwrap()
}

/// Restores a solution and checks the invariants every constrained solution must meet.
fn check_solution(
    instance: &SPInstance,
    constraints: &Constraints,
    solution: &SPSolution,
) -> SPProblem {
    let mut prob = SPProblem::new(instance.clone()).unwrap();
    prob.restore(solution);
    assert!(
        prob.item_demand_qtys().iter().all(|&q| q == 0),
        "not every item was placed"
    );
    let tracker = CollisionTracker::new(prob.layout(), constraints.fixed_flags());
    assert_eq!(
        tracker.get_total_loss(),
        0.0,
        "the final solution is not feasible"
    );
    assert!(
        prob.strip_width() >= constraints.min_width,
        "strip narrower than its fixed items"
    );
    for (item_idx, d_transf) in constraints.fixed_placements() {
        let placed = prob
            .layout()
            .placed_items()
            .values()
            .filter(|pi| pi.item().idx() == item_idx)
            .collect::<Vec<_>>();
        assert_eq!(placed.len(), 1);
        assert_eq!(
            placed[0].d_transf(),
            d_transf,
            "fixed item {item_idx} moved"
        );
    }
    prob
}

/// The original (input) shape of a placed item, in strip coordinates.
fn raw_bbox(instance: &SPInstance, item_id: usize, d_transf: &DTransformation) -> Rect {
    let item = instance.item(item_id);
    let to_strip = item
        .shape_orig()
        .pre_transform
        .compose()
        .transform_from_decomposed(d_transf);
    item.shape_orig().shape.transform_clone(&to_strip).bbox()
}

/// Splits `item_id` of an external instance: `n_fixed` copies become new demand-1 items.
fn split(ext: &mut ExtSPInstance, item_id: usize, n_fixed: u64) -> Vec<usize> {
    ext.items[item_id].demand -= n_fixed;
    (0..n_fixed)
        .map(|_| {
            let mut copy = ext.items[item_id].clone();
            copy.base.id = ext.items.len() as u64;
            copy.demand = 1;
            ext.items.push(copy);
            ext.items.len() - 1
        })
        .collect()
}

#[test_case("shirts"; "shirts")]
#[test_case("swim"; "swim")]
fn fixed_items_stay_put(name: &str) {
    let config = config();
    let (mut ext, _) = io::read_spp_input(Path::new(&format!("data/input/{name}.json"))).unwrap();
    let fixed_ids = split(&mut ext, 0, 2);
    let instance = import(&ext, &config);

    // Both copies touch the strip's bottom-left corner and each other: trusted, never a loss.
    let bbox = instance.item(fixed_ids[0]).shape_orig().bbox();
    let mut per_item = vec![PlacementConstraint::Free; instance.items.len()];
    per_item[fixed_ids[0]] = PlacementConstraint::fixed_from_ext(
        instance.item(fixed_ids[0]),
        0.0,
        (-bbox.x_min, -bbox.y_min),
    );
    per_item[fixed_ids[1]] = PlacementConstraint::fixed_from_ext(
        instance.item(fixed_ids[1]),
        0.0,
        (bbox.width() - bbox.x_min, -bbox.y_min),
    );
    let constraints = Arc::new(Constraints::new(&instance, per_item).unwrap());
    assert!(constraints.min_width >= 2.0 * bbox.width());

    let solution = solve(&instance, &constraints, &config);
    check_solution(&instance, &constraints, &solution);
}

#[test]
fn fixed_item_far_right_sets_the_minimum_width() {
    let config = config();
    let mut ext = synthetic();
    let fixed = split(&mut ext, 1, 1)[0];
    let instance = import(&ext, &config);
    let mut per_item = vec![PlacementConstraint::Free; instance.items.len()];
    per_item[fixed] =
        PlacementConstraint::fixed_from_ext(instance.item(fixed), 90.0, (500.0, 10.0));
    let constraints = Arc::new(Constraints::new(&instance, per_item).unwrap());
    assert!(constraints.min_width > 500.0);

    let solution = solve(&instance, &constraints, &config);
    let prob = check_solution(&instance, &constraints, &solution);
    assert!(prob.strip_width() >= constraints.min_width);
}

fn polygon(points: &[(f32, f32)]) -> ExtShape {
    ExtShape::SimplePolygon(ExtSPolygon(points.to_vec()))
}

fn rotations(angles: &[f32]) -> ExtOrientation {
    ExtOrientation {
        rotation: ExtRotation::Discrete {
            angles: angles.to_vec(),
        },
        reflection_axes: vec![],
    }
}

fn item(id: u64, shape: ExtShape, demand: u64, orientations: &[f32]) -> ExtItem {
    ExtItem {
        base: BaseItem {
            id,
            orientation: rotations(orientations),
            shape,
            min_quality: None,
        },
        demand,
    }
}

/// Triangles (edge 0 is their base), rectangles and L-shapes on a 60 high strip.
fn synthetic() -> ExtSPInstance {
    ExtSPInstance {
        name: "synthetic".into(),
        min_item_separation: 0.0,
        strip_height: 60.0,
        items: vec![
            item(
                0,
                polygon(&[(0.0, 0.0), (30.0, 0.0), (15.0, 20.0)]),
                6,
                &[0.0, 180.0],
            ),
            item(
                1,
                polygon(&[(0.0, 0.0), (30.0, 0.0), (30.0, 15.0), (0.0, 15.0)]),
                6,
                &[0.0, 90.0, 180.0, 270.0],
            ),
            item(
                2,
                polygon(&[
                    (0.0, 0.0),
                    (20.0, 0.0),
                    (20.0, 8.0),
                    (8.0, 8.0),
                    (8.0, 20.0),
                    (0.0, 20.0),
                ]),
                4,
                &[0.0, 90.0, 180.0, 270.0],
            ),
        ],
    }
}

#[test_case(&[(0.0, Side::Bottom)], 0.0; "bottom")]
#[test_case(&[(180.0, Side::Top)], 0.0; "top")]
#[test_case(&[(0.0, Side::Bottom), (180.0, Side::Top)], 0.0; "either")]
#[test_case(&[(0.0, Side::Bottom), (180.0, Side::Top)], 2.0; "either_with_separation")]
fn edge_line_items_stay_on_their_line(lines: &[(f32, Side)], separation: f32) {
    let config = config();
    let mut ext = synthetic();
    ext.min_item_separation = separation;
    ext.items[0].base.orientation = rotations(&lines.iter().map(|(r, _)| *r).collect::<Vec<_>>());
    let instance = import(&ext, &config);
    let mut per_item = vec![PlacementConstraint::Free; instance.items.len()];
    per_item[0] = PlacementConstraint::edge_lines(instance.item(0), lines);
    let constraints = Arc::new(Constraints::new(&instance, per_item).unwrap());

    let solution = solve(&instance, &constraints, &config);
    let prob = check_solution(&instance, &constraints, &solution);

    let PlacementConstraint::EdgeLine { lines } = constraints.get(0) else {
        unreachable!()
    };
    let cont = prob.layout().container().outer_cd().bbox();
    for pi in prob
        .layout()
        .placed_items()
        .values()
        .filter(|pi| pi.item().idx() == 0)
    {
        let line = lines
            .iter()
            .find(|l| rotation_gap(l.rotation, pi.d_transf().rotation()) < 1e-5)
            .unwrap_or_else(|| {
                panic!(
                    "edge-line item at rotation {} has no line (lines {:?})",
                    pi.d_transf().rotation(),
                    lines
                )
            });
        assert!(
            (pi.d_transf().translation().1 - line.y(cont)).abs() < 1e-4,
            "edge-line item left its line"
        );
        // The base edge of the original triangle lies `separation` (+ epsilon) from the strip edge.
        let raw = raw_bbox(&instance, 0, &pi.d_transf());
        let distance = match line.side {
            Side::Bottom => raw.y_min,
            Side::Top => ext.strip_height - raw.y_max,
        };
        assert!(
            (distance - separation).abs() < 0.01,
            "edge {distance} from the strip edge, expected {separation}"
        );
    }
}

#[test]
fn invalid_constraints_are_rejected() {
    let config = config();
    let ext = synthetic();
    let instance = import(&ext, &config);
    let free = vec![PlacementConstraint::Free; instance.items.len()];

    assert!(
        Constraints::new(&instance, free[..1].to_vec()).is_err(),
        "wrong length"
    );

    let mut fixed_with_demand = free.clone();
    fixed_with_demand[1] = PlacementConstraint::fixed_from_ext(instance.item(1), 0.0, (0.0, 0.0));
    assert!(
        Constraints::new(&instance, fixed_with_demand).is_err(),
        "fixed item with demand 6"
    );

    let mut bad_rotation = free.clone();
    bad_rotation[0] = PlacementConstraint::edge_lines(instance.item(0), &[(45.0, Side::Bottom)]);
    assert!(
        Constraints::new(&instance, bad_rotation).is_err(),
        "rotation not allowed"
    );

    let mut no_lines = free;
    no_lines[0] = PlacementConstraint::EdgeLine { lines: vec![] };
    assert!(Constraints::new(&instance, no_lines).is_err(), "no lines");
}

#[test]
fn no_constraints_is_none() {
    let config = config();
    let instance = import(&synthetic(), &config);
    let constraints = Constraints::none(&instance);
    assert!(constraints.is_none());
    assert_eq!(constraints.min_width, 0.0);
    assert!((0..instance.items.len()).all(|id| constraints.is_movable(id)));
}
