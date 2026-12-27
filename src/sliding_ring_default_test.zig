const std = @import("std");
const t = std.testing;
const tf = @import("transformer.zig");

test "sliding ring default: LESTO_SLIDING_RING is on when unset or 1, off for 0 or any other value" {
    try t.expect(tf.slidingRingValue(null));
    try t.expect(tf.slidingRingValue("1"));
    for ([_][*:0]const u8{ "0", "", "yes", "true", "2", "11", " 1", "1 " }) |v| {
        try t.expect(!tf.slidingRingValue(v));
    }

    const saved = tf.sliding_ring_override;
    defer tf.sliding_ring_override = saved;
    tf.sliding_ring_override = false;
    try t.expect(!tf.slidingRingEnabled());
    tf.sliding_ring_override = true;
    try t.expect(tf.slidingRingEnabled());
}

test "sliding ring default with --prefix-cache-disk: only an explicit 1 keeps the ring on" {
    const EnvValue = @import("drafter.zig").EnvValue;
    const Notice = tf.SlidingRingNotice;
    for ([_]bool{ false, true }) |disk| {
        try t.expectEqual(!disk, tf.slidingRingDecision(.unset, disk));
        const unset: ?Notice = if (disk) .default_off else null;
        for ([_]?bool{ null, false, true }) |engaged| {
            try t.expectEqual(unset, tf.slidingRingNotice(.unset, disk, engaged));
        }

        try t.expect(tf.slidingRingDecision(.on, disk));
        try t.expect(tf.slidingRingNotice(.on, disk, null) == null);
        const on: ?Notice = if (disk) .engaged else null;
        const declined: ?Notice = if (disk) .declined else null;
        try t.expectEqual(on, tf.slidingRingNotice(.on, disk, true));
        try t.expectEqual(declined, tf.slidingRingNotice(.on, disk, false));

        for ([_]EnvValue{ .off, .other }) |env| {
            try t.expect(!tf.slidingRingDecision(env, disk));
            for ([_]?bool{ null, false, true }) |engaged| {
                try t.expect(tf.slidingRingNotice(env, disk, engaged) == null);
            }
        }
    }
}

test "sliding ring default: LESTO_SLIDING_RING_SINK is on when unset or 1, off for 0 or any other value" {
    try t.expect(tf.slidingRingSinkValue(null));
    try t.expect(tf.slidingRingSinkValue("1"));
    for ([_][*:0]const u8{ "0", "", "yes", "true", "2", "11", " 1", "1 " }) |v| {
        try t.expect(!tf.slidingRingSinkValue(v));
    }

    const saved = tf.sliding_ring_sink_override;
    defer tf.sliding_ring_sink_override = saved;
    tf.sliding_ring_sink_override = false;
    try t.expect(!tf.slidingRingSinkEnabled());
    tf.sliding_ring_sink_override = true;
    try t.expect(tf.slidingRingSinkEnabled());
}
