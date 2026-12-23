use crate::constraints::{rotation_gap, EdgeLine, PlacementConstraint};
use itertools::Itertools;
use jagua_rs::entities::Item;
use jagua_rs::geometry::geo_enums::RotationRange;
use jagua_rs::geometry::geo_traits::TransformableFrom;
use jagua_rs::geometry::primitives::Rect;
use jagua_rs::geometry::{normalize_rotation, DTransformation, Transformation};
use ordered_float::OrderedFloat;
use rand::prelude::IndexedRandom;
use rand::{Rng, RngExt};
use std::f32::consts::PI;
use std::ops::Range;

const ROT_N_SAMPLES: usize = 16; // number of rotations to sample for continuous rotation

/// A sampler that creates uniform samples for an item within a bounding box
#[derive(Clone, Debug)]
pub struct UniformBBoxSampler {
    /// The allowed poses and their corresponding x and y ranges
    pose_entries: Vec<PoseEntry>,
}

#[derive(Clone, Debug)]
struct PoseEntry {
    pub reflected: bool,
    pub r: f32,
    pub x_range: Range<f32>,
    pub y: YSample,
}

#[derive(Clone, Debug)]
enum YSample {
    /// y is sampled uniformly from this range
    Range(Range<f32>),
    /// y is fixed (edge-line items)
    Fixed(f32),
}

impl UniformBBoxSampler {
    pub fn new(sample_bbox: Rect, item: &Item, container_bbox: Rect, constraint: &PlacementConstraint) -> Option<Self> {
        if let PlacementConstraint::EdgeLine { lines } = constraint {
            return Self::new_edge_line(sample_bbox, item, container_bbox, lines);
        }
        let mut shape_buffer = item.shape_cd().as_ref().clone();

        let sample_x_range = sample_bbox.x_min..sample_bbox.x_max;
        let sample_y_range = sample_bbox.y_min..sample_bbox.y_max;

        // for each allowed pose, calculate the sample ranges (x and y)
        // where the item resides fully inside the container and is within the sample bounding box
        let pose_entries = allowed_poses(item)
            .filter_map(|(reflected, r)| {
                let pose = DTransformation::new(r, (0.0, 0.0)).with_reflection(reflected);
                let shape_bbox = shape_buffer.transform_from(item.shape_cd().as_ref(), &pose.compose()).bbox();

                //narrow the container range to account for the transformed shape
                let cont_x_range = (container_bbox.x_min - shape_bbox.x_min)..(container_bbox.x_max - shape_bbox.x_max);
                let cont_y_range = (container_bbox.y_min - shape_bbox.y_min)..(container_bbox.y_max - shape_bbox.y_max);

                //intersect with the sample bbox
                let x_range = intersect_range(&cont_x_range, &sample_x_range)?;
                let y_range = intersect_range(&cont_y_range, &sample_y_range)?;

                Some(PoseEntry { reflected, r, x_range, y: YSample::Range(y_range) })
            }).collect_vec();

        match pose_entries.is_empty() {
            true => None,
            false => Some(Self { pose_entries }),
        }
    }

    /// One entry per line: x is sampled, y is the line's (if it lies within the sample bbox).
    /// Edge lines are unreflected poses, so an edge-line item is never mirrored.
    fn new_edge_line(sample_bbox: Rect, item: &Item, container_bbox: Rect, lines: &[EdgeLine]) -> Option<Self> {
        let mut shape_buffer = item.shape_cd().as_ref().clone();
        let sample_x_range = sample_bbox.x_min..sample_bbox.x_max;
        let pose_entries = lines.iter()
            .filter_map(|line| {
                let shape_bbox = shape_buffer.transform_from(item.shape_cd().as_ref(), &Transformation::from_rotation(line.rotation)).bbox();
                let cont_x_range = (container_bbox.x_min - shape_bbox.x_min)..(container_bbox.x_max - shape_bbox.x_max);
                let x_range = intersect_range(&cont_x_range, &sample_x_range)?;
                let y = line.y(container_bbox);
                let fits = shape_bbox.height() < container_bbox.height();
                let in_sample = sample_bbox.y_min <= y && y <= sample_bbox.y_max;
                (fits && in_sample).then_some(PoseEntry { reflected: false, r: line.rotation, x_range, y: YSample::Fixed(y) })
            }).collect_vec();

        match pose_entries.is_empty() {
            true => None,
            false => Some(Self { pose_entries }),
        }
    }

    pub fn sample(&self, rng: &mut impl Rng) -> DTransformation {
        // randomly select a pose
        let entry = self.pose_entries.choose(rng).unwrap();

        // sample a random x and y value within the valid range
        let x_sample = sample_axis(&entry.x_range, rng);
        let y_sample = match &entry.y {
            YSample::Range(range) => sample_axis(range, rng),
            YSample::Fixed(y) => *y,
        };

        DTransformation::new(entry.r, (x_sample, y_sample)).with_reflection(entry.reflected)
    }
}

/// The allowed `(reflected, rotation)` poses of an item, unreflected ones first.
/// Continuous rotation is represented by `ROT_N_SAMPLES` evenly spaced rotations.
pub fn allowed_poses(item: &Item) -> impl Iterator<Item = (bool, f32)> + '_ {
    let orientations = item.allowed_orientations();
    [(false, Some(orientations.rotations())), (true, orientations.rotations_after_reflection())]
        .into_iter()
        .filter_map(|(reflected, range)| Some((reflected, range?)))
        .flat_map(|(reflected, range)| {
            let rotations = match range {
                RotationRange::None => vec![0.0],
                RotationRange::Discrete(r) => r.clone(),
                RotationRange::Continuous => {
                    let step = (2.0 * PI) / ROT_N_SAMPLES as f32;
                    (0..ROT_N_SAMPLES).map(|i| i as f32 * step).collect_vec()
                }
            };
            rotations.into_iter().map(move |r| (reflected, r))
        })
}

// Equal endpoints describe one candidate coordinate. Collision checks still decide
// whether that candidate is a valid placement.
fn sample_axis(range: &Range<f32>, rng: &mut impl Rng) -> f32 {
    if range.start == range.end {
        range.start
    } else {
        rng.random_range(range.clone())
    }
}

fn intersect_range(a: &Range<f32>, b: &Range<f32>) -> Option<Range<f32>> {
    if [a, b].iter().any(|r| !r.start.is_finite() || !r.end.is_finite() || r.start > r.end) {
        return None;
    }
    let start = a.start.max(b.start);
    let end = a.end.min(b.end);
    (start <= end).then_some(start..end)
}

/// Converts a sample transformation to the closest feasible transformation: the rotation is mapped
/// to the closest allowed one, and edge-line items are moved onto the line of that rotation.
///
/// The reflection bit is kept when the item allows reflection, and the rotation is then mapped onto
/// the rotations allowed after reflection. It is dropped when the item does not allow reflection.
pub fn convert_sample_to_closest_feasible(dt: DTransformation, item: &Item, constraint: &PlacementConstraint, container_bbox: Rect) -> DTransformation {
    if let PlacementConstraint::EdgeLine { lines } = constraint {
        let line = lines.iter()
            .min_by_key(|l| OrderedFloat(rotation_gap(dt.rotation(), l.rotation)))
            .expect("edge-line items have at least one line");
        return DTransformation::new(line.rotation, (dt.translation().0, line.y(container_bbox)));
    }
    let orientations = item.allowed_orientations();
    let (reflected, rotations) = match (dt.reflected, orientations.rotations_after_reflection()) {
        (true, Some(after)) => (true, after),
        _ => (false, orientations.rotations()),
    };
    let feasible_rotation = match rotations {
        RotationRange::None => 0.0,
        RotationRange::Discrete(v) => {
            // find the closest rotation in the discrete set
            v.iter().min_by_key(|&&r| {
                // make sure to normalize the delta to the range [-PI, PI]
                let norm_delta = normalize_rotation(dt.rotation() - r);
                OrderedFloat(norm_delta.abs())
            }).cloned().unwrap()
        }
        RotationRange::Continuous => {
            // for continuous rotation, we can just use the sample rotation
            dt.rotation()
        }
    };
    DTransformation::new(feasible_rotation, dt.translation()).with_reflection(reflected)
}
