// Transpose each 1024-channel block from [lane, 8, 4] to [8, lane, 4].
// Bit shifts match dec_up_bf, including signed zeros and subnormals.
const uint t = thread_position_in_grid.x;
const uint src = (t & ~255u) + (t & 31u) * 8u + ((t >> 5) & 7u);
const uint2 a = ((const device uint2*)x)[src];
((device float4*)out)[t] = as_type<float4>(uint4(a.x << 16, a.x & 0xffff0000u, a.y << 16, a.y & 0xffff0000u));
