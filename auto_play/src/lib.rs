//! Core library of the `auto_play` runner.
pub mod action;
pub mod agent;
pub mod input;
pub mod executor;
#[cfg(windows)]
pub mod sendinput;
pub mod controller;
pub mod privacy;
pub mod frame;
pub mod capture;
pub mod backend;
pub mod control;
