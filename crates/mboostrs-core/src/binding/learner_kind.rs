//! One table of the learner kinds a binding selects by name.
//!
//! A binding receives each learner as a specification whose kind is a
//! string. [`LearnerKind::parse`] is the only place that string is read; the
//! bindings then match on the enum. Because that match has no catch-all arm
//! for a known kind, a kind added here is a compile error in every binding
//! until it is either handled or refused there on purpose.
//!
//! The variants are spellings, not concepts: R's binding calls a one-column
//! `bols` `"scalar"` and a tree `"tree"`, so those are variants of their own,
//! and each binding still accepts exactly the names it accepted before.

/// A learner kind named in a binding's learner specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LearnerKind {
    /// `"scalar"`: R's spelling of a one-column linear learner.
    Scalar,
    /// `"block"`: R's multi-column linear learner (a factor or matrix).
    Block,
    /// `"bols"`: linear learner.
    Bols,
    /// `"bbs"`: penalized B-spline.
    Bbs,
    /// `"kronecker_bbs"`: B-spline crossed with a linear block.
    KroneckerBbs,
    /// `"bns"`: natural cubic spline.
    Bns,
    /// `"brandom"`: ridge-penalized random effect.
    Brandom,
    /// `"bmrf"`: Markov random field over neighbouring regions.
    Bmrf,
    /// `"bspatial"`: tensor-product B-spline over two coordinates.
    Bspatial,
    /// `"bmono"`: monotone or otherwise shape-constrained B-spline.
    Bmono,
    /// `"bconstrained"`: linear learner with inequality constraints.
    Bconstrained,
    /// `"tree"`: R's spelling of a regression tree.
    Tree,
    /// `"btree"`: regression tree.
    Btree,
    /// `"bhinge"`: hinge (piecewise-linear) basis.
    Bhinge,
    /// `"bkernel"`: kernel learner.
    Bkernel,
    /// `"bkernel_nystrom"`: kernel learner with a Nystrom approximation.
    BkernelNystrom,
    /// `"buser"`: user-supplied design and penalty.
    Buser,
}

/// Every kind with its name, in the order of the enum.
pub const LEARNER_KINDS: [(&str, LearnerKind); 17] = [
    ("scalar", LearnerKind::Scalar),
    ("block", LearnerKind::Block),
    ("bols", LearnerKind::Bols),
    ("bbs", LearnerKind::Bbs),
    ("kronecker_bbs", LearnerKind::KroneckerBbs),
    ("bns", LearnerKind::Bns),
    ("brandom", LearnerKind::Brandom),
    ("bmrf", LearnerKind::Bmrf),
    ("bspatial", LearnerKind::Bspatial),
    ("bmono", LearnerKind::Bmono),
    ("bconstrained", LearnerKind::Bconstrained),
    ("tree", LearnerKind::Tree),
    ("btree", LearnerKind::Btree),
    ("bhinge", LearnerKind::Bhinge),
    ("bkernel", LearnerKind::Bkernel),
    ("bkernel_nystrom", LearnerKind::BkernelNystrom),
    ("buser", LearnerKind::Buser),
];

impl LearnerKind {
    /// The kind called `name`, or `None` when no learner has that name. Each
    /// binding words the unknown-kind error itself.
    pub fn parse(name: &str) -> Option<Self> {
        LEARNER_KINDS
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, kind)| *kind)
    }

    /// The name [`LearnerKind::parse`] reads as this kind. The match is
    /// exhaustive, so a new variant cannot be added without a name.
    pub fn name(self) -> &'static str {
        match self {
            LearnerKind::Scalar => "scalar",
            LearnerKind::Block => "block",
            LearnerKind::Bols => "bols",
            LearnerKind::Bbs => "bbs",
            LearnerKind::KroneckerBbs => "kronecker_bbs",
            LearnerKind::Bns => "bns",
            LearnerKind::Brandom => "brandom",
            LearnerKind::Bmrf => "bmrf",
            LearnerKind::Bspatial => "bspatial",
            LearnerKind::Bmono => "bmono",
            LearnerKind::Bconstrained => "bconstrained",
            LearnerKind::Tree => "tree",
            LearnerKind::Btree => "btree",
            LearnerKind::Bhinge => "bhinge",
            LearnerKind::Bkernel => "bkernel",
            LearnerKind::BkernelNystrom => "bkernel_nystrom",
            LearnerKind::Buser => "buser",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_name_round_trips() {
        for (name, kind) in LEARNER_KINDS {
            assert_eq!(LearnerKind::parse(name), Some(kind));
            assert_eq!(kind.name(), name);
        }
    }

    #[test]
    fn names_are_distinct() {
        let mut names: Vec<_> = LEARNER_KINDS.iter().map(|(name, _)| *name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), LEARNER_KINDS.len());
    }

    #[test]
    fn unknown_and_differently_cased_names_are_none() {
        assert_eq!(LearnerKind::parse("bspline"), None);
        assert_eq!(LearnerKind::parse("BBS"), None);
        assert_eq!(LearnerKind::parse(""), None);
    }
}
