//! dsgb10 front-end: tokeniser, chat encoding, OpenAI-compatible server and the rank-0 protocol.

pub mod ahead;
pub mod bodytime;
pub mod charge;
pub mod dashboard;
pub mod encoding;
pub mod engine;
pub mod lease;
pub mod fans;
pub mod gate;
pub mod guard;
pub mod kept;
pub mod linger;
pub mod listen;
pub mod memory;
pub mod mock;
pub mod protocol;
pub mod pyjson;
pub mod repair;
pub mod served;
pub mod server;
pub mod session;
#[cfg(test)]
pub mod testsock;
pub mod tokenizer;
pub mod vision;
pub mod video;
