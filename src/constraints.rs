//! Placement constraints on items: fixed (pre-placed) items and edge-line items.
//!
//! * [`PlacementConstraint::Fixed`] items stay exactly at their transformation. The optimizer
//!   never moves, swaps or shifts them, and the strip never becomes narrower than they need
//!   ([`Constraints::min_width`]). Fixed items are trusted: they carry no container loss and no
//!   loss against other fixed items, so the caller is responsible for their validity.
//! * [`PlacementConstraint::EdgeLine`] items keep one edge on the bottom or top line of the
//!   strip. Each allowed rotation is tied to one side ([`EdgeLine`]); only x is free.
//!
//! Constraints are indexed by item index (`Item::idx`). A fixed item has a demand of exactly 1, so callers split
//! an item with several fixed copies into one item per fixed copy.

use crate::consts::{EDGE_LINE_EPSILON_MIN, EDGE_LINE_EPSILON_RATIO};
use jagua_rs::entities::Item;
use jagua_rs::geometry::geo_enums::RotationRange;
use jagua_rs::geometry::geo_traits::Transformable;
use jagua_rs::geometry::primitives::Rect;
use jagua_rs::geometry::{DTransformation, Transformation, normalize_rotation};
use jagua_rs::io::import::ext_to_int_transformation;
use jagua_rs::probs::spp::entities::SPInstance;
use std::f32::consts::PI;
use std::sync::Arc;

/// Rotations (radians) closer than this are considered equal.
const ROTATION_TOLERANCE: f32 = 1e-4;

/// Relative margin added to the width that fixed items need, so they never touch the strip end.
const MIN_WIDTH_MARGIN: f32 = 1e-5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The line y = 0 of the strip (offset by the item separation).
    Bottom,
    /// The line y = strip height (offset by the item separation).
    Top,
}

/// One allowed orientation of an edge-line item and the strip edge it is aligned with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeLine {
    /// Rotation in radians (internal convention).
    pub rotation: f32,
    pub side: Side,
    /// Vertical extent of the item's collision shape at this rotation, relative to its origin.
    pub y_min: f32,
    pub y_max: f32,
}

impl EdgeLine {
    pub fn new(item: &Item, rotation: f32, side: Side) -> Self {
        let bbox = item
            .shape_cd()
            .transform_clone(&Transformation::from_rotation(rotation))
            .bbox();
        EdgeLine {
            rotation,
            side,
            y_min: bbox.y_min,
            y_max: bbox.y_max,
        }
    }

    /// The y translation that puts the item on its line inside the (collision) container bbox.
    pub fn y(&self, container_bbox: Rect) -> f32 {
        let eps = edge_line_epsilon(container_bbox);
        match self.side {
            Side::Bottom => container_bbox.y_min - self.y_min + eps,
            Side::Top => container_bbox.y_max - self.y_max - eps,
        }
    }
}

/// Gap kept between an edge-line item and its strip edge: touching counts as a collision.
pub fn edge_line_epsilon(container_bbox: Rect) -> f32 {
    f32::max(
        EDGE_LINE_EPSILON_MIN,
        EDGE_LINE_EPSILON_RATIO * container_bbox.height(),
    )
}

#[derive(Clone, Debug, PartialEq)]
pub enum PlacementConstraint {
    /// No constraint.
    Free,
    /// The item stays at this internal transformation.
    Fixed { d_transf: DTransformation },
    /// The item sits on one of these lines (one per allowed rotation).
    EdgeLine { lines: Vec<EdgeLine> },
}

impl PlacementConstraint {
    /// A fixed placement given in the external convention: rotation in degrees, applied to the
    /// original (input) shape about its origin, followed by the translation.
    pub fn fixed_from_ext(item: &Item, rotation_deg: f32, translation: (f32, f32)) -> Self {
        let ext = DTransformation::new(rotation_deg.to_radians(), translation);
        PlacementConstraint::Fixed {
            d_transf: ext_to_int_transformation(&ext, &item.shape_orig().pre_transform),
        }
    }

    /// An edge-line constraint from (rotation in degrees, side) pairs.
    pub fn edge_lines(item: &Item, lines: &[(f32, Side)]) -> Self {
        PlacementConstraint::EdgeLine {
            lines: lines
                .iter()
                .map(|&(deg, side)| EdgeLine::new(item, deg.to_radians(), side))
                .collect(),
        }
    }
}

/// The placement constraints of every item in an instance, shared by all optimizer components.
#[derive(Clone, Debug)]
pub struct Constraints {
    /// Indexed by item index.
    pub per_item: Vec<PlacementConstraint>,
    /// The strip may never be narrower than this (the extent of the fixed items).
    pub min_width: f32,
    fixed: Arc<[bool]>,
}

impl Constraints {
    /// No constraints: the optimizer behaves exactly as without this module.
    pub fn none(instance: &SPInstance) -> Self {
        let n = instance.items.len();
        Constraints {
            per_item: vec![PlacementConstraint::Free; n],
            min_width: 0.0,
            fixed: vec![false; n].into(),
        }
    }

    pub fn new(instance: &SPInstance, per_item: Vec<PlacementConstraint>) -> Result<Self, String> {
        if per_item.len() != instance.items.len() {
            return Err(format!(
                "expected {} item constraints, got {}",
                instance.items.len(),
                per_item.len()
            ));
        }
        let mut min_width: f32 = 0.0;
        for (idx, constraint) in per_item.iter().enumerate() {
            let (item, demand) = &instance.items[idx];
            match constraint {
                PlacementConstraint::Free => {}
                PlacementConstraint::Fixed { d_transf } => {
                    if *demand != 1 {
                        return Err(format!(
                            "fixed item {idx} must have a demand of 1, not {demand}"
                        ));
                    }
                    let to_strip = item
                        .shape_orig()
                        .pre_transform
                        .compose()
                        .transform_from_decomposed(d_transf);
                    let x_max = item
                        .shape_orig()
                        .shape
                        .transform_clone(&to_strip)
                        .bbox()
                        .x_max;
                    if !x_max.is_finite() {
                        return Err(format!("fixed item {idx} has a non-finite placement"));
                    }
                    min_width = min_width.max(x_max * (1.0 + MIN_WIDTH_MARGIN));
                }
                PlacementConstraint::EdgeLine { lines } => {
                    if lines.is_empty() {
                        return Err(format!("edge-line item {idx} has no lines"));
                    }
                    if let Some(line) = lines.iter().find(|l| !rotation_allowed(item, l.rotation)) {
                        return Err(format!(
                            "edge-line item {idx}: rotation {:.4} rad is not an allowed rotation",
                            line.rotation
                        ));
                    }
                }
            }
        }
        let fixed = per_item
            .iter()
            .map(|c| matches!(c, PlacementConstraint::Fixed { .. }))
            .collect();
        Ok(Constraints {
            per_item,
            min_width,
            fixed,
        })
    }

    pub fn get(&self, item_idx: usize) -> &PlacementConstraint {
        &self.per_item[item_idx]
    }

    pub fn is_fixed(&self, item_idx: usize) -> bool {
        self.fixed[item_idx]
    }

    pub fn is_movable(&self, item_idx: usize) -> bool {
        !self.fixed[item_idx]
    }

    /// Flags (by item index) of fixed items, cheap to share with collision trackers.
    pub fn fixed_flags(&self) -> Arc<[bool]> {
        self.fixed.clone()
    }

    /// Whether every item is free: then the optimizer runs unchanged.
    pub fn is_none(&self) -> bool {
        self.per_item
            .iter()
            .all(|c| *c == PlacementConstraint::Free)
    }

    /// The fixed items and their transformations.
    pub fn fixed_placements(&self) -> impl Iterator<Item = (usize, DTransformation)> + '_ {
        self.per_item
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| match c {
                PlacementConstraint::Fixed { d_transf } => Some((idx, *d_transf)),
                _ => None,
            })
    }

    /// The strip width clamped so it never drops below [`Constraints::min_width`].
    pub fn clamp_width(&self, width: f32) -> f32 {
        width.max(self.min_width)
    }
}

/// The smallest angle (radians, in [0, π]) between two rotations.
pub fn rotation_gap(a: f32, b: f32) -> f32 {
    let d = normalize_rotation(a - b); // in [0, 2π)
    f32::min(d, 2.0 * PI - d)
}

/// Whether `rotation` (radians) is one of the item's allowed (unreflected) rotations.
pub fn rotation_allowed(item: &Item, rotation: f32) -> bool {
    match item.allowed_orientations().rotations() {
        RotationRange::None => rotation_gap(rotation, 0.0) <= ROTATION_TOLERANCE,
        RotationRange::Discrete(v) => v
            .iter()
            .any(|r| rotation_gap(rotation, *r) <= ROTATION_TOLERANCE),
        RotationRange::Continuous => true,
    }
}
