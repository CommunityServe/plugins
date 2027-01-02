// five_join: the beginning of a launch that reads a product of `x` made by `five.metal`: x[v] = xinv sum_i coeff[i] pieces[i, v], in F32, for the
// text behind it, by the threadgroup's JOINERS threads. N outputs.
threadgroup float4 joined[N / 4];
for (int v = int(thread_index_in_threadgroup); v < N / 4; v += JOINERS) {
  float4 acc = float4(0.0f);
  #pragma clang loop unroll(full)
  for (int i = 0; i < 5; ++i) acc = metal::fma(float4(coeff[i]), ((const device float4*)pieces)[i * (N / 4) + v], acc);
  joined[v] = acc * coeff[5];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const threadgroup float* x = (const threadgroup float*)joined;
