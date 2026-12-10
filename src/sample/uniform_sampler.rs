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
    /// The list of possible rotations and their corresponding x and y ranges
    rot_entries: Vec<RotEntry>,
}

#[derive(Clone, Debug)]
struct RotEntry {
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
        let rotations = match &item.allowed_rotation {
            RotationRange::None => &vec![0.0],
            RotationRange::Discrete(r) => r,
            RotationRange::Continuous => {
                // for continuous rotation, we sample a set of rotations spaced evenly
                let step = (2.0 * PI) / ROT_N_SAMPLES as f32;
                &(0..ROT_N_SAMPLES)
                    .map(|i| i as f32 * step)
                    .collect_vec()
            }
        };

        let mut shape_buffer = item.shape_cd.as_ref().clone();

        let sample_x_range = sample_bbox.x_min..sample_bbox.x_max;
        let sample_y_range = sample_bbox.y_min..sample_bbox.y_max;

        // for each possible rotation, calculate the sample ranges (x and y)
        // where the item resides fully inside the container and is within the sample bounding box
        let rot_entries = rotations.iter()
            .filter_map(|&r| {
                let r_shape_bbox = shape_buffer.transform_from(item.shape_cd.as_ref(), &Transformation::from_rotation(r)).bbox;

                //narrow the container range to account for the rotated shape
                let cont_x_range = (container_bbox.x_min - r_shape_bbox.x_min)..(container_bbox.x_max - r_shape_bbox.x_max);
                let cont_y_range = (container_bbox.y_min - r_shape_bbox.y_min)..(container_bbox.y_max - r_shape_bbox.y_max);

                //intersect with the sample bbox
                let x_range = intersect_range(&cont_x_range, &sample_x_range);
                let y_range = intersect_range(&cont_y_range, &sample_y_range);

                //make sure the ranges are not empty
                if x_range.is_empty() || y_range.is_empty() {
                    None
                } else {
                    Some(RotEntry { r, x_range, y: YSample::Range(y_range) })
                }
            }).collect_vec();

        match rot_entries.is_empty() {
            true => None,
            false => Some(Self { rot_entries }),
        }
    }

    /// One entry per line: x is sampled, y is the line's (if it lies within the sample bbox).
    fn new_edge_line(sample_bbox: Rect, item: &Item, container_bbox: Rect, lines: &[EdgeLine]) -> Option<Self> {
        let mut shape_buffer = item.shape_cd.as_ref().clone();
        let sample_x_range = sample_bbox.x_min..sample_bbox.x_max;
        let rot_entries = lines.iter()
            .filter_map(|line| {
                let r_shape_bbox = shape_buffer.transform_from(item.shape_cd.as_ref(), &Transformation::from_rotation(line.rotation)).bbox;
                let cont_x_range = (container_bbox.x_min - r_shape_bbox.x_min)..(container_bbox.x_max - r_shape_bbox.x_max);
                let x_range = intersect_range(&cont_x_range, &sample_x_range);
                let y = line.y(container_bbox);
                let fits = r_shape_bbox.height() < container_bbox.height();
                let in_sample = sample_bbox.y_min <= y && y <= sample_bbox.y_max;
                (!x_range.is_empty() && fits && in_sample).then_some(RotEntry { r: line.rotation, x_range, y: YSample::Fixed(y) })
            }).collect_vec();

        match rot_entries.is_empty() {
            true => None,
            false => Some(Self { rot_entries }),
        }
    }

    pub fn sample(&self, rng: &mut impl Rng) -> DTransformation {
        // randomly select a rotation
        let r_entry = self.rot_entries.choose(rng).unwrap();

        // sample a random x and y value within the valid range
        let r = r_entry.r;
        let x_sample = rng.random_range(r_entry.x_range.clone());
        let y_sample = match &r_entry.y {
            YSample::Range(range) => rng.random_range(range.clone()),
            YSample::Fixed(y) => *y,
        };

        DTransformation::new(r, (x_sample, y_sample))
    }
}

fn intersect_range(a: &Range<f32>, b: &Range<f32>) -> Range<f32> {
    let min = f32::max(a.start, b.start);
    let max = f32::min(a.end, b.end);
    min..max
}

/// Converts a sample transformation to the closest feasible transformation: the rotation is mapped
/// to the closest allowed one, and edge-line items are moved onto the line of that rotation.
pub fn convert_sample_to_closest_feasible(dt: DTransformation, item: &Item, constraint: &PlacementConstraint, container_bbox: Rect) -> DTransformation {
    if let PlacementConstraint::EdgeLine { lines } = constraint {
        let line = lines.iter()
            .min_by_key(|l| OrderedFloat(rotation_gap(dt.rotation(), l.rotation)))
            .expect("edge-line items have at least one line");
        return DTransformation::new(line.rotation, (dt.translation().0, line.y(container_bbox)));
    }
    let feasible_rotation = match &item.allowed_rotation {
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
    DTransformation::new(feasible_rotation, dt.translation())
}