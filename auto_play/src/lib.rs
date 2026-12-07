//! Core library of the `auto_play` runner.
pub mod action;
pub mod agent;
pub mod backend;
pub mod capture;
pub mod control;
pub mod controller;
pub mod executor;
pub mod frame;
pub mod hooks;
pub mod input;
pub mod pad;
pub mod privacy;
pub mod prompt;
pub mod runner;
#[cfg(windows)]
pub mod sendinput;
#[cfg(windows)]
pub mod wgc;
