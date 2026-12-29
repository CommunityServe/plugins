const int behind = g - NT, q_groups = QN / (OUTS * SGS);
const bool first = behind < q_groups;
const int N = first ? QN : KN;
const int e = ((first ? behind : behind - q_groups) * SGS + int(simdgroup_index_in_threadgroup)) * OUTS;
const device uint* w = first ? q_w : kv_w;
const device bfloat* s = first ? q_s : kv_s;
const device bfloat* b = first ? q_b : kv_b;
device float* out = first ? q_rows : kv_rows;
