//! Ergo's conformance run on its own.
//!
//! The registry suite (`registry_test_core.zig` -> `expectRegistrySlice`) walks every
//! registered plugin in one test with `try`, so the first plugin that fails aborts the
//! rest and ergo may never run. This isolates ergo: the same shared suite, this plugin
//! alone, runnable under `--test-filter` and legible on its own.
//!
//! It checks what the suite checks — the fixture loads, the cache layout and bill are
//! consistent, and `forward` serves finite `[rows, vocab]` logits in prefill, decode
//! and verify — not numerical parity against transformers. That parity is
//! `tests/dump_ergo_fixtures.py`'s job and a separate Zig comparison, not yet written.

const conformance = @import("../../sdk/testing/conformance.zig");
const ergo = @import("plugin.zig");

test "ergo: the conformance suite on this plugin alone" {
    try conformance.expectPlugin(ergo);
}