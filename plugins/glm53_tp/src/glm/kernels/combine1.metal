// copied_from: mlx-serve src/plugins/glm5_next/kernels/combine1.metal at b41c29277.
#pragma clang fp contract(off) reassociate(off)
const uint i = thread_position_in_grid.x;
const uint width = threads_per_grid.x;
const device float4* d = (const device float4*)down;
float4 total = 0;
for (uint j = 0; j < TOP; ++j) {
    const float4 product = float4(bfloat4(d[j * width + i])) * weights[j];
    total = product + total;
}
const bfloat4 shared_row = bfloat4(d[TOP * width + i]);
((device bfloat4*)out)[i] = bfloat4(float4(bfloat4(total)) + float4(shared_row));
