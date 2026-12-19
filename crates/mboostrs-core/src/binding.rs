//! Helpers the Python and R bindings share, not part of the stable Rust API.
//!
//! Both bindings receive families and learners as strings plus numeric
//! parameter maps. This module turns those into core types once, so the
//! bindings cannot drift apart. The spellings here are the bindings' wire
//! format, including names only one binding uses, so a Rust caller should
//! build families and learners directly instead
//! ([`crate::families`], [`crate::learners::LearnerBlueprint`]).
//!
//! It is `#[doc(hidden)]` and outside semver: it changes whenever a binding's
//! wire format does.

pub mod family_config;
pub mod learner_kind;

pub use family_config::{
    is_survival_family_name, survival_response_width, FamilyConfig, FamilyConfigError, FAMILY_NAMES,
};
pub use learner_kind::{LearnerKind, LEARNER_KINDS};
