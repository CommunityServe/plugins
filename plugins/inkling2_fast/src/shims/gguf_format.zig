//! mlx-serve's GGUF format (`sdk/quant/gguf/format.zig`) as the copied readers name it: only its table's name, which
//! they compare with the format the host answered (`formats.claimant`).

const quant = @import("mlx_serve").abi.quant;

pub const table: struct { name: quant.Str } = .{ .name = quant.Str.of("gguf") };
