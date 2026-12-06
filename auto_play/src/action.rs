//! Action strings shared with the training side.
//!
//! The format is defined once in `spec/action_format.md` and verified on both
//! sides against `spec/fixtures/actions.json`.

use std::fmt;

const START: &str = "<|action_start|>";
const END: &str = "<|action_end|>";
const ABS: &str = "<use_absolute> ";
/// Number of 33 ms key chunks per 200 ms step.
pub const N_CHUNKS: usize = 6;
/// Maximum keys held in one chunk.
pub const MAX_KEYS: usize = 4;

/// One 200 ms action step: a movement prefix and six key chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Action {
    /// `true` for `<use_absolute>` menu mode (absolute cursor target).
    pub absolute: bool,
    /// Relative dX, or absolute X in 1280x720 space.
    pub x: i32,
    /// Relative dY, or absolute Y in 1280x720 space.
    pub y: i32,
    /// Wheel steps in `[-5, 5]`.
    pub z: i32,
    /// Key names held during each 33 ms chunk.
    pub chunks: [Vec<String>; N_CHUNKS],
}

/// Reasons an action string is rejected.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ActionError {
    /// The string does not follow the spec layout.
    #[error("malformed action: {0}")]
    Malformed(String),
    /// A numeric field is outside its allowed range.
    #[error("{0} out of range")]
    OutOfRange(&'static str),
}

fn check(name: &'static str, v: i32, lo: i32, hi: i32) -> Result<(), ActionError> {
    if (lo..=hi).contains(&v) {
        Ok(())
    } else {
        Err(ActionError::OutOfRange(name))
    }
}

/// Parses a canonical action string, rejecting anything that would not round-trip.
pub fn parse(s: &str) -> Result<Action, ActionError> {
    let body = s
        .strip_prefix(START)
        .and_then(|b| b.strip_suffix(END))
        .ok_or_else(|| ActionError::Malformed("missing markers".into()))?;
    let (absolute, body) = match body.strip_prefix(ABS) {
        Some(rest) => (true, rest),
        None => (false, body),
    };
    let parts: Vec<&str> = body.split(" ; ").collect();
    if parts.len() != N_CHUNKS + 1 {
        return Err(ActionError::Malformed(format!(
            "expected {N_CHUNKS} chunks"
        )));
    }
    let nums: Vec<i32> = parts[0]
        .split(' ')
        .map(str::parse)
        .collect::<Result<_, _>>()
        .map_err(|_| ActionError::Malformed(format!("bad prefix {:?}", parts[0])))?;
    let [x, y, z] = nums[..] else {
        return Err(ActionError::Malformed("prefix needs 3 numbers".into()));
    };
    if absolute {
        check("x", x, 0, 1279)?;
        check("y", y, 0, 719)?;
    } else {
        check("dx", x, -1000, 1000)?;
        check("dy", y, -1000, 1000)?;
    }
    check("z", z, -5, 5)?;
    let chunks: [Vec<String>; N_CHUNKS] =
        std::array::from_fn(|i| parts[i + 1].split_whitespace().map(String::from).collect());
    if chunks.iter().any(|c| c.len() > MAX_KEYS) {
        return Err(ActionError::Malformed(format!(
            "more than {MAX_KEYS} keys in a chunk"
        )));
    }
    let action = Action {
        absolute,
        x,
        y,
        z,
        chunks,
    };
    if action.to_string() != s {
        return Err(ActionError::Malformed("non-canonical spacing".into()));
    }
    Ok(action)
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<String> = self.chunks.iter().map(|c| c.join(" ")).collect();
        let abs = if self.absolute { ABS } else { "" };
        write!(
            f,
            "{START}{abs}{} {} {} ; {}{END}",
            self.x,
            self.y,
            self.z,
            keys.join(" ; ")
        )
    }
}
